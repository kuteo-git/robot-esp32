import time
import uuid
import asyncio
from typing import Dict, Any, TYPE_CHECKING

if TYPE_CHECKING:
    from core.connection import ConnectionHandler

from core.utils.dialogue import Message
from core.providers.asr.dto.dto import InterfaceType
from core.handle.abortHandle import handleAbortMessage
from core.handle.receiveAudioHandle import startToChat
from core.handle.reportHandle import enqueue_asr_report
from core.handle.sendAudioHandle import send_stt_message, send_tts_message, sendAudio
from core.handle.textMessageHandler import TextMessageHandler
from core.handle.textMessageType import TextMessageType
from core.utils.util import remove_punctuation_and_length, audio_to_data
from core.providers.tts.dto.dto import ContentType, TTSMessageDTO, SentenceType


TAG = __name__
# What the LLM is told the user said when a wake word opens a chat with enable_greeting on.
WAKE_GREETING = "Xin chào"

class ListenTextMessageHandler(TextMessageHandler):
    """Listen消息处理器"""

    @property
    def message_type(self) -> TextMessageType:
        return TextMessageType.LISTEN

    async def handle(self, conn: "ConnectionHandler", msg_json: Dict[str, Any]) -> None:
        if "mode" in msg_json:
            conn.client_listen_mode = msg_json["mode"]
            conn.logger.bind(tag=TAG).debug(
                f"客户端拾音模式：{conn.client_listen_mode}"
            )
        state = msg_json.get("state")
        if state == "start":
            # 设备从播放模式切回录音模式,清除所有音频状态和缓冲区
            conn.reset_audio_states()
        elif state == "stop":
            conn.client_voice_stop = True
            if conn.asr is None:
                return  # the background init has not built the ASR yet; there is no audio either
            if conn.asr.interface_type == InterfaceType.STREAM:
                # 流式模式下，发送结束请求
                asyncio.create_task(conn.asr._send_stop_request())
            else:
                # 非流式模式：直接触发ASR识别
                if len(conn.asr_audio) > 0:
                    asr_audio_task = conn.asr_audio.copy()
                    conn.reset_audio_states()

                    if len(asr_audio_task) > 0:
                        await conn.asr.handle_voice_stop(conn, asr_audio_task)
        elif state == "detect":
            conn.client_have_voice = False
            conn.reset_audio_states()
            if "text" in msg_json:
                conn.last_activity_time = time.time() * 1000
                # A typed command arrives complete, so it is always meant to take effect NOW --
                # interrupt whatever is playing. startToChat's own abort cannot do it: this message
                # carries mode "manual" (see above), and its guard skips manual mode, which is there
                # for push-to-talk audio capture, not for text. Without this, anything said while a
                # long answer was playing -- most visibly the news bulletin, which runs for minutes
                # -- was simply ignored until it finished.
                if conn.client_is_speaking:
                    await handleAbortMessage(conn)
                original_text = msg_json["text"]  # 保留原始文本
                filtered_len, filtered_text = remove_punctuation_and_length(
                    original_text
                )

                # 检查是否是设备呼叫指令 [device_call]
                if original_text.startswith("[device_call]"):
                    # 提取 tag 后的文本
                    call_text = original_text[len("[device_call]"):].strip()
                    conn.logger.bind(tag=TAG).info(f"Received device call command: {call_text}")

                    # 准备开始新会话. The abort above leaves client_abort set, and the TTS worker
                    # drops everything while it is, so clear it as every other new turn does.
                    conn.client_abort = False
                    conn.sentence_id = uuid.uuid4().hex

                    await send_stt_message(conn, call_text)
                    conn.tts.store_tts_text(conn.sentence_id, call_text)
                    conn.tts.tts_text_queue.put(TTSMessageDTO(sentence_id=conn.sentence_id, sentence_type=SentenceType.FIRST, content_type=ContentType.ACTION))
                    conn.tts.tts_one_sentence(conn, ContentType.TEXT, content_detail=call_text)
                    conn.tts.tts_text_queue.put(TTSMessageDTO(sentence_id=conn.sentence_id, sentence_type=SentenceType.LAST, content_type=ContentType.ACTION))

                    # 添加到对话历史，让模型理解上下文
                    conn.dialogue.put(Message(role="assistant", content=call_text))
                    return

                # 识别是否是唤醒词
                is_wakeup_words = filtered_text in conn.config.get("wakeup_words")
                # 是否开启唤醒词回复
                enable_greeting = conn.config.get("enable_greeting", True)

                if is_wakeup_words and not enable_greeting:
                    # Wake word + tắt lời chào: KHÔNG gọi LLM (tránh LLM bịa từ mỗi chữ "Alexa").
                    # Tuỳ chọn: phát 1 tiếng "ding" ngắn báo đã thức (wakeup_awake_sound), rồi sẵn sàng nghe lệnh.
                    await send_stt_message(conn, original_text)
                    if conn.config.get("wakeup_awake_sound", False):
                        try:
                            awake_voice = conn.config.get(
                                "wakeup_awake_voice", "config/assets/tts_notify.mp3"
                            )
                            await send_tts_message(conn, "start")
                            audios = await audio_to_data(awake_voice, is_opus=True)
                            await sendAudio(conn, audios)
                        except Exception as e:
                            conn.logger.bind(tag=TAG).warning(f"Phát tiếng awake lỗi: {e}")
                    await send_tts_message(conn, "stop", None)
                    conn.client_is_speaking = False
                elif is_wakeup_words:
                    conn.just_woken_up = True
                    # 上报纯文字数据（复用ASR上报功能，但不提供音频数据）
                    enqueue_asr_report(conn, WAKE_GREETING, [])
                    await startToChat(conn, WAKE_GREETING)
                else:
                    # No just_woken_up here: it mutes 2s from the next audio packet to keep a spoken
                    # wake word's tail out of ASR. A typed command has no tail, and on the R1 that
                    # next packet is the start of the user's question.
                    # 上报纯文字数据（复用ASR上报功能，但不提供音频数据）
                    enqueue_asr_report(conn, original_text, [])
                    # 否则需要LLM对文字内容进行答复
                    await startToChat(conn, original_text)