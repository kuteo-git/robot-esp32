import socket
import threading
import httpx
import openai
from openai.types import CompletionUsage
from config.logger import setup_logging
from core.utils.util import check_model_key
from core.providers.llm.base import LLMProviderBase
from urllib.parse import urlparse

TAG = __name__
logger = setup_logging()

# 需要禁用思考模式的平台域名及其对应参数（默认关闭思考模式）
THINKING_DISABLED_DOMAINS = {
    "aliyuncs.com": {"enable_thinking": False},
    "bigmodel.cn": {"thinking": {"type": "disabled"}},
    "moonshot.cn": {"thinking": {"type": "disabled"}},
    "moonshot.ai": {"thinking": {"type": "disabled"}},  # Kimi K2.5 quốc tế: tắt thinking -> nhanh ~2s (cần temperature=0.6)
    "volces.com": {"thinking": {"type": "disabled"}},
}

_thread_call = threading.local()  # the _Call whose request this thread is making


def _note_socket(event, info):
    if event == "connection.connect_tcp.complete":
        call = getattr(_thread_call, "call", None)
        if call is not None:
            call.connected(info["return_value"].get_extra_info("socket"))


def _trace_request(request):
    request.extensions["trace"] = _note_socket


class _Call:
    """One streamed completion. hang_up(), from any thread, ends it at once: shutting the socket
    down is the only thing that frees a read blocked on a router that has not answered yet
    (closing the stream from another thread does not). The client opens a connection per
    request, so the socket is known before the first byte comes back."""

    def __init__(self, open_stream, parse):
        self._open, self._parse = open_stream, parse
        self._socket = None
        self._hung_up = False

    def __iter__(self):
        _thread_call.call = self
        try:
            stream = self._open()
        finally:
            _thread_call.call = None
        try:
            if not self._hung_up:
                yield from self._parse(stream)
        finally:
            stream.close()

    def connected(self, sock):
        self._socket = sock
        if self._hung_up:
            self._shutdown()

    def hang_up(self):
        self._hung_up = True
        if self._socket is not None:
            self._shutdown()

    def _shutdown(self):
        try:
            self._socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


def strip_thinking(content, speaking):
    """The part of one streamed chunk outside <think>...</think>, and whether the stream is outside
    one after it. `speaking` is that state before the chunk; a chunk may open and close several."""
    kept = []
    while content:
        if speaking:
            before, tag, content = content.partition("<think>")
            kept.append(before)
            speaking = not tag
        else:
            _, tag, content = content.partition("</think>")
            speaking = bool(tag)
            if not tag:
                break
    return "".join(kept), speaking


class LLMProvider(LLMProviderBase):
    def __init__(self, config):
        self.model_name = config.get("model_name")
        self.api_key = config.get("api_key")
        if "base_url" in config:
            self.base_url = config.get("base_url")
        else:
            self.base_url = config.get("url")
        
        timeout_config = config.get("timeout")
        if isinstance(timeout_config, dict):
            # 细粒度超时配置
            custom_timeout = httpx.Timeout(
                pool=timeout_config.get("pool", 2.0),
                connect=timeout_config.get("connect", 3.0),
                write=timeout_config.get("write", 5.0),
                read=timeout_config.get("read", 60.0)
            )
        elif isinstance(timeout_config, (int, float)) and timeout_config > 0:
            # 兼容旧的单一超时配置（整数或浮点数）
            custom_timeout = httpx.Timeout(timeout_config)
        else:
            # Not configured: bounded, so a stalled provider gives the turn back (and the user
            # hears the error line) instead of holding it for five minutes.
            custom_timeout = httpx.Timeout(connect=5.0, read=45.0, write=10.0, pool=5.0)

        param_defaults = {
            "max_tokens": int,
            "temperature": lambda x: round(float(x), 1),
            "top_p": lambda x: round(float(x), 1),
            "frequency_penalty": lambda x: round(float(x), 1),
        }

        for param, converter in param_defaults.items():
            value = config.get(param)
            try:
                setattr(
                    self,
                    param,
                    converter(value) if value not in (None, "") else None,
                )
            except (ValueError, TypeError):
                setattr(self, param, None)

        logger.debug(
            f"意图识别参数初始化: {self.temperature}, {self.max_tokens}, {self.top_p}, {self.frequency_penalty}"
        )

        model_key_msg = check_model_key("LLM", self.api_key)
        if model_key_msg:
            logger.bind(tag=TAG).error(model_key_msg)
        self.client = openai.OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=custom_timeout,
            http_client=httpx.Client(
                timeout=custom_timeout,
                limits=httpx.Limits(max_keepalive_connections=0),
                follow_redirects=True,
                event_hooks={"request": [_trace_request]},
            ),
        )

    @staticmethod
    def normalize_dialogue(dialogue):
        """自动修复 dialogue 中缺失 content 的消息"""
        for msg in dialogue:
            if "role" in msg and "content" not in msg:
                msg["content"] = ""
        return dialogue

    def _apply_thinking_disabled(self, request_params: dict):
        """根据域名自动禁用思考模式"""
        parsed_url = urlparse(self.base_url)
        domain = parsed_url.netloc
        for disabled_domain, params in THINKING_DISABLED_DOMAINS.items():
            if disabled_domain in domain:
                request_params.setdefault("extra_body", {}).update(params)
                logger.bind(tag=TAG).info(f"for domain {domain} Disable thinking mode, params: {params}")
                break

    def response(self, session_id, dialogue, **kwargs):
        dialogue = self.normalize_dialogue(dialogue)

        request_params = {
            "model": self.model_name,
            "messages": dialogue,
            "stream": True,
        }

        # 添加可选参数,只有当参数不为None时才添加
        optional_params = {
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "temperature": kwargs.get("temperature", self.temperature),
            "top_p": kwargs.get("top_p", self.top_p),
            "frequency_penalty": kwargs.get("frequency_penalty", self.frequency_penalty),
        }

        for key, value in optional_params.items():
            if value is not None:
                request_params[key] = value

        # 禁用思考模式
        self._apply_thinking_disabled(request_params)

        def text(responses):
            is_active = True
            for chunk in responses:
                try:
                    delta = chunk.choices[0].delta if getattr(chunk, "choices", None) else None
                    content = getattr(delta, "content", "") if delta else ""
                except IndexError:
                    content = ""
                if content:
                    content, is_active = strip_thinking(content, is_active)
                    if content:
                        yield content

        return _Call(lambda: self.client.chat.completions.create(**request_params), text)

    def response_with_functions(self, session_id, dialogue, functions=None, **kwargs):
        dialogue = self.normalize_dialogue(dialogue)

        request_params = {
            "model": self.model_name,
            "messages": dialogue,
            "stream": True,
            "tools": functions,
        }

        optional_params = {
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "temperature": kwargs.get("temperature", self.temperature),
            "top_p": kwargs.get("top_p", self.top_p),
            "frequency_penalty": kwargs.get("frequency_penalty", self.frequency_penalty),
        }

        for key, value in optional_params.items():
            if value is not None:
                request_params[key] = value

        # 禁用思考模式
        self._apply_thinking_disabled(request_params)

        def text_and_tools(stream):
            for chunk in stream:
                if getattr(chunk, "choices", None):
                    delta = chunk.choices[0].delta
                    content = getattr(delta, "content", "")
                    tool_calls = getattr(delta, "tool_calls", None)
                    yield content, tool_calls
                elif isinstance(getattr(chunk, "usage", None), CompletionUsage):
                    usage_info = getattr(chunk, "usage", None)
                    logger.bind(tag=TAG).info(
                        f"Token 消耗：输入 {getattr(usage_info, 'prompt_tokens', '未知')}，"
                        f"输出 {getattr(usage_info, 'completion_tokens', '未知')}，"
                        f"共计 {getattr(usage_info, 'total_tokens', '未知')}"
                    )

        return _Call(lambda: self.client.chat.completions.create(**request_params), text_and_tools)
