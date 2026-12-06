import json
import uuid
import asyncio
import unicodedata
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.connection import ConnectionHandler
from core.utils.dialogue import Message
from core.providers.tts.dto.dto import ContentType
from core.handle.helloHandle import checkWakeupWords
from plugins_func.register import Action, ActionResponse, all_function_registry
from core.handle.sendAudioHandle import send_stt_message
from core.handle.reportHandle import enqueue_tool_report
from core.utils.util import remove_punctuation_and_length
from core.providers.tts.dto.dto import TTSMessageDTO, SentenceType

TAG = __name__


async def handle_user_intent(conn: "ConnectionHandler", text):
    # 预处理输入文本，处理可能的JSON格式
    try:
        if text.strip().startswith("{") and text.strip().endswith("}"):
            parsed_data = json.loads(text)
            if isinstance(parsed_data, dict) and "content" in parsed_data:
                text = parsed_data["content"]  # 提取content用于意图分析
                conn.current_speaker = parsed_data.get("speaker")  # 保留说话人信息
    except (json.JSONDecodeError, TypeError):
        pass

    # 检查是否有明确的退出命令
    _, filtered_text = remove_punctuation_and_length(text)
    if await check_direct_exit(conn, filtered_text):
        return True

    # 检查是否是唤醒词
    if await checkWakeupWords(conn, filtered_text):
        return True

    # Raw text, not filtered_text: this one echoes what was said back to the chat panel, and
    # remove_punctuation_and_length strips spaces, so the filtered form would display as "đọcbảntin".
    if await check_direct_news(conn, text):
        return True

    if conn.intent_type == "function_call":
        # 使用支持function calling的聊天方法,不再进行意图分析
        return False
    # 使用LLM进行意图分析
    intent_result = await analyze_intent_with_llm(conn, text)
    if not intent_result:
        return False
    # 会话开始时生成sentence_id
    conn.sentence_id = str(uuid.uuid4().hex)
    # 处理各种意图
    return await process_intent_result(conn, intent_result, text)


def _command_key(text):
    """Case, punctuation, spacing and Unicode composition do not change a command:
    Whisper writes "Tạm biệt!", the config may say "tạm biệt" or "tạmbiệt"."""
    return "".join(
        c for c in unicodedata.normalize("NFC", text or "").lower()
        if not (c.isspace() or unicodedata.category(c)[0] in "PS")
    )


async def check_direct_exit(conn: "ConnectionHandler", text):
    """检查是否有明确的退出命令"""
    key = _command_key(text)
    if key and any(key == _command_key(cmd) for cmd in conn.cmd_exit):
        conn.logger.bind(tag=TAG).info(f"Recognized explicit exit command: {text}")
        await send_stt_message(conn, text)
        await conn.close()
        return True
    return False


# Phrases that mean exactly one thing and should never be interpreted. Kept beside the exit and
# wake-word checks above because it is the same idea: a fixed command, handled by code.
NEWS_TOOL = "get_news_bulletin"
# Written with spaces for readability, matched without: remove_punctuation_and_length strips
# spaces as well as punctuation, so its output is "đọcbảntin" and a spaced constant never matches.
DIRECT_NEWS_CMDS = frozenset(
    c.replace(" ", "")
    for c in ("đọc bản tin", "doc ban tin", "nghe bản tin", "nghe ban tin",
              "điểm tin", "diem tin", "điểm báo", "diem bao",
              "đọc điểm tin", "doc diem tin", "nghe điểm tin", "nghe diem tin")
)


async def check_direct_news(conn: "ConnectionHandler", text):
    """Run the news bulletin straight away, with no LLM turn in front of it.

    The daily alarm fires this phrase as a typed query, so it used to go through the LLM like any
    sentence -- and the LLM, in persona, streamed a line of its own before emitting the tool call.
    At 06:30 the speaker would suddenly announce itself, which is startling rather than pleasant,
    and the bulletin could not even begin until that turn had finished. There is nothing to
    interpret here: the phrase has exactly one meaning, so it goes straight to the tool. That also
    removes an LLM round-trip from the wait and makes the schedule, the panel's test button and
    saying it out loud behave identically.
    """
    # Matched normalized, DISPLAYED raw. remove_punctuation_and_length strips spaces as well as
    # punctuation, so reusing its output for the echo put "đọcbảntin" in the chat panel.
    _, normalized = remove_punctuation_and_length(text)
    if normalized.lower().strip() not in DIRECT_NEWS_CMDS:
        return False
    func_item = all_function_registry.get(NEWS_TOOL)
    if func_item is None or not _tool_enabled(conn, NEWS_TOOL):
        # Not this device's tool -> fall through, so a device without it still gets whatever the
        # normal path would have said rather than silently doing nothing.
        return False
    conn.logger.bind(tag=TAG).info(f"Direct news command: {text!r} (bỏ qua LLM)")
    await send_stt_message(conn, text)
    # startToChat clears this before a normal turn, but it returns as soon as an intent reports
    # itself handled, so this path never got that far. Asking for the bulletin while something else
    # was playing therefore left the abort flag set, and the thinking loop and TTS both bail on it
    # -- the bulletin would have been cut off the moment it started.
    conn.client_abort = False
    conn.sentence_id = str(uuid.uuid4().hex)
    # SYSTEM_CTL takes conn (see ServerPluginExecutor.execute). It returns immediately after
    # scheduling the work, so there is nothing to await here. spoken_filler=False: nothing was
    # said before this, so the tool should not hold back waiting for a filler that never comes.
    func_item.func(conn, spoken_filler=False)
    return True


def _tool_enabled(conn: "ConnectionHandler", name):
    try:
        return any(
            (d.get("function") or {}).get("name") == name
            for d in conn.func_handler.get_functions() or []
        )
    except Exception:
        return False


async def analyze_intent_with_llm(conn: "ConnectionHandler", text):
    """使用LLM分析用户意图"""
    if not hasattr(conn, "intent") or not conn.intent:
        conn.logger.bind(tag=TAG).warning("Intent recognition service not initialized")
        return None

    # 对话历史记录
    dialogue = conn.dialogue
    try:
        intent_result = await conn.intent.detect_intent(conn, dialogue.dialogue, text)
        return intent_result
    except Exception as e:
        conn.logger.bind(tag=TAG).error(f"Intent recognition failed: {str(e)}")

    return None


async def process_intent_result(
    conn: "ConnectionHandler", intent_result, original_text
):
    """处理意图识别结果"""
    try:
        # 尝试将结果解析为JSON
        intent_data = json.loads(intent_result)

        # 检查是否有function_call
        if "function_call" in intent_data:
            # 直接从意图识别获取了function_call
            conn.logger.bind(tag=TAG).debug(
                f"检测到function_call格式的意图结果: {intent_data['function_call']['name']}"
            )
            function_name = intent_data["function_call"]["name"]
            if function_name == "continue_chat":
                return False

            if function_name == "result_for_context":
                await send_stt_message(conn, original_text)
                conn.client_abort = False

                def process_context_result():
                    conn.dialogue.put(Message(role="user", content=original_text))

                    from core.utils.current_time import get_current_time_info

                    current_time, today_date, today_weekday, lunar_date = (
                        get_current_time_info()
                    )

                    # 构建带上下文的基础提示
                    context_prompt = (
                        f"Giờ hiện tại: {current_time}\n"
                        f"Hôm nay: {today_date} ({today_weekday})\n"
                        f"Âm lịch: {lunar_date}\n\n"
                        f"Dựa vào thông tin trên, trả lời câu hỏi của người dùng: {original_text}"
                    )

                    response = conn.intent.replyResult(context_prompt, original_text)
                    speak_txt(conn, response)

                conn.executor.submit(process_context_result)
                return True

            function_args = {}
            if "arguments" in intent_data["function_call"]:
                function_args = intent_data["function_call"]["arguments"]
                if function_args is None:
                    function_args = {}
            # 确保参数是字符串格式的JSON
            if isinstance(function_args, dict):
                function_args = json.dumps(function_args)

            function_call_data = {
                "name": function_name,
                "id": str(uuid.uuid4().hex),
                "arguments": function_args,
            }

            await send_stt_message(conn, original_text)
            conn.client_abort = False

            # 准备工具调用参数
            tool_input = {}
            if function_args:
                if isinstance(function_args, str):
                    tool_input = json.loads(function_args) if function_args else {}
                elif isinstance(function_args, dict):
                    tool_input = function_args

            # 上报工具调用
            enqueue_tool_report(conn, function_name, tool_input)

            # 使用executor执行函数调用和结果处理
            def process_function_call():
                conn.dialogue.put(Message(role="user", content=original_text))
                
                # 工具调用超时时间
                tool_call_timeout = int(conn.config.get("tool_call_timeout", 30))
                # 使用统一工具处理器处理所有工具调用
                try:
                    result = asyncio.run_coroutine_threadsafe(
                        conn.func_handler.handle_llm_function_call(
                            conn, function_call_data
                        ),
                        conn.loop,
                    ).result(timeout=tool_call_timeout)
                except Exception as e:
                    conn.logger.bind(tag=TAG).error(f"Tool call failed: {e}")
                    result = ActionResponse(
                        action=Action.ERROR, result="Gọi công cụ quá lâu, lát thử lại nha", response="Gọi công cụ quá lâu, lát thử lại nha"
                    )

                # 上报工具调用结果
                if result:
                    enqueue_tool_report(conn, function_name, tool_input, str(result.result) if result.result else None, report_tool_call=False)

                    if result.action == Action.RESPONSE:  # 直接回复前端
                        text = result.response
                        if text is not None:
                            speak_txt(conn, text)
                    elif result.action == Action.REQLLM:  # 调用函数后再请求llm生成回复
                        text = result.result
                        conn.dialogue.put(Message(role="tool", content=text))
                        llm_result = conn.intent.replyResult(text, original_text)
                        if llm_result is None:
                            llm_result = text
                        speak_txt(conn, llm_result)
                    elif (
                        result.action == Action.NOTFOUND
                        or result.action == Action.ERROR
                    ):
                        text = result.response if result.response else result.result
                        if text is not None:
                            speak_txt(conn, text)
                    elif function_name != "play_music":
                        # For backward compatibility with original code
                        # 获取当前最新的文本索引
                        text = result.response
                        if text is None:
                            text = result.result
                        if text is not None:
                            speak_txt(conn, text)

            # 将函数执行放在线程池中
            conn.executor.submit(process_function_call)
            return True
        return False
    except json.JSONDecodeError as e:
        conn.logger.bind(tag=TAG).error(f"Error processing intent result: {e}")
        return False


def speak_txt(conn: "ConnectionHandler", text):
    # 记录文本到 sentence_id 映射
    conn.tts.store_tts_text(conn.sentence_id, text)

    conn.tts.tts_text_queue.put(
        TTSMessageDTO(
            sentence_id=conn.sentence_id,
            sentence_type=SentenceType.FIRST,
            content_type=ContentType.ACTION,
        )
    )
    conn.tts.tts_one_sentence(conn, ContentType.TEXT, content_detail=text)
    conn.tts.tts_text_queue.put(
        TTSMessageDTO(
            sentence_id=conn.sentence_id,
            sentence_type=SentenceType.LAST,
            content_type=ContentType.ACTION,
        )
    )
    conn.dialogue.put(Message(role="assistant", content=text))
