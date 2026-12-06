"""In-process end-to-end harness: the real xiaozhi websocket server with fake providers.

What is real: websockets server, WebSocketServer, ConnectionHandler, text/hello/listen/abort
handlers, dialogue, the tool handler and the plugin registry, the TTS worker threads and the
opus encoder, the send-audio path, the idle timeout.
What is fake (no network, no models): LLM, TTS synthesis (a sine wave), ASR, VAD, and the
tools (`qa_weather`; `handle_exit_intent` is the product's own).

The config comes from the TRACKED `config.yaml` only. `data/.config.yaml` (the live config with
secrets) is never read: load_config() is not called.

Usage (from the xiaozhi-server dir):

    async with QAServer(llm=FakeLLM(...)) as srv:
        dev = await srv.connect()          # hello + welcome done
        await dev.say("thời tiết hôm nay")  # listen/detect with text
        msgs = await dev.until_tts_stop()

Run any tests/test_qa_e2e_*.py with the services venv python.
"""

import asyncio
import copy
import io
import json
import math
import os
import shutil
import socket
import struct
import sys
import tempfile
import threading
import time
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # provider_loader and the assets use cwd-relative paths

import requests  # noqa: E402
import websockets  # noqa: E402

# No test may touch a real service (weather :8010, OmniRoute, whois...): every outgoing
# `requests` call is refused and recorded here, so a test can assert on what the server tried.
BLOCKED_REQUESTS = []
NET_ROUTES = {}  # url prefix -> fn(method, url, kwargs) -> response-like; a test's own fake service


def _blocked_request(self, method, url, *a, **k):
    for prefix, fn in NET_ROUTES.items():
        if str(url).startswith(prefix):
            return fn(str(method).upper(), str(url), k)
    BLOCKED_REQUESTS.append((str(method).upper(), str(url)))
    raise requests.exceptions.ConnectionError(f"qa harness: network disabled ({method} {url})")


requests.sessions.Session.request = _blocked_request

from config.config_loader import read_config  # noqa: E402
from core.providers.llm.base import LLMProviderBase  # noqa: E402
from core.providers.tts.base import TTSProviderBase  # noqa: E402
from core.providers.asr.base import ASRProviderBase  # noqa: E402
from core.providers.asr.dto.dto import InterfaceType  # noqa: E402
from core.providers.vad.base import VADProviderBase  # noqa: E402
from plugins_func.register import (  # noqa: E402
    register_function, ToolType, ActionResponse, Action, all_function_registry,
)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    assert port > 18000 or True
    return port


# ---------------------------------------------------------------- fakes

class _ToolCall:
    """Shape of an OpenAI streaming tool-call delta."""

    def __init__(self, name, arguments, call_id="call-1", index=0):
        self.index = index
        self.id = call_id
        self.function = type("F", (), {"name": name, "arguments": arguments})()


class FakeLLM(LLMProviderBase):
    """Plays a script chosen by the last user message.

    script(user_text, call_no) -> list of steps:
      ("text", str)            stream a chunk
      ("tool", name, args_str) stream a tool call
      ("raise", Exception)     raise
      ("wait", Event, secs)    block until the event is set (or secs pass)
      ("sleep", secs)
    A plain str is shorthand for [("text", str)].
    """

    def __init__(self, script):
        self.script = script
        self.dialogues = []  # every dialogue the server sent, as lists of dicts
        self.calls = 0
        self.closed = 0
        self._lock = threading.Lock()

    def _steps(self, dialogue):
        with self._lock:
            self.calls += 1
            n = self.calls
            self.dialogues.append(copy.deepcopy(list(dialogue)))
        last_user = ""
        for m in reversed(dialogue):
            if m.get("role") == "user":
                last_user = m.get("content") or ""
                break
        steps = self.script(last_user, n, dialogue) if callable(self.script) else self.script
        if isinstance(steps, str):
            steps = [("text", steps)]
        return steps

    def _run(self, steps, with_tools):
        try:
            for st in steps:
                kind = st[0]
                if kind == "text":
                    yield (st[1], None) if with_tools else st[1]
                elif kind == "tool":
                    if with_tools:
                        yield None, [_ToolCall(st[1], st[2])]
                elif kind == "toolstream":
                    # ("toolstream", name, [arg pieces]): one tool call streamed in deltas
                    if with_tools:
                        for i, piece in enumerate(st[2]):
                            tc = _ToolCall(st[1] if i == 0 else None, piece, call_id="call-d" if i == 0 else None)
                            yield None, [tc]
                elif kind == "raise":
                    raise st[1]
                elif kind == "wait":
                    st[1].wait(st[2] if len(st) > 2 else 30)
                elif kind == "sleep":
                    time.sleep(st[1])
        finally:
            self.closed += 1

    def response(self, session_id, dialogue, **kw):
        yield from self._run(self._steps(dialogue), False)

    def response_with_functions(self, session_id, dialogue, functions=None):
        self.last_functions = functions
        yield from self._run(self._steps(dialogue), True)


def _wav_bytes(seconds=0.25, rate=16000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        n = int(seconds * rate)
        w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(i / 8.0))) for i in range(n)))
    return buf.getvalue()


class FakeTTS(TTSProviderBase):
    """The real TTS pipeline (text split, markdown clean, opus encode, send) over a sine wave."""

    spoken = []  # every text the synth was asked for, in order
    fail_on = None  # substring: synth raises for texts containing it
    delay = 0.0

    def __init__(self, config, delete_audio_file):
        super().__init__(config, delete_audio_file)
        self.audio_file_type = "wav"
        self.output_file = config.get("output_dir", tempfile.gettempdir())

    async def text_to_speak(self, text, output_file):
        FakeTTS.spoken.append(text)
        if FakeTTS.delay:
            await asyncio.sleep(FakeTTS.delay)
        if FakeTTS.fail_on and FakeTTS.fail_on in text:
            raise RuntimeError("fake tts failure")
        data = _wav_bytes()
        if output_file:
            with open(output_file, "wb") as f:
                f.write(data)
        else:
            return data


class FakeASR(ASRProviderBase):
    interface_type = InterfaceType.LOCAL
    text = "xin chào"

    def __init__(self, config=None, delete_audio_file=True):
        super().__init__()
        self.output_dir = tempfile.gettempdir()
        self.delete_audio_file = True

    async def speech_to_text(self, opus_data, session_id, audio_format="opus", artifacts=None):
        return FakeASR.text, None


class FakeVAD(VADProviderBase):
    voice = False

    def __init__(self, config=None):
        pass

    def is_vad(self, conn, data):
        # Same contract as SileroVAD: voice marks the connection, silence after voice ends the phrase.
        if FakeVAD.voice:
            conn.client_have_voice = True
            conn.vad_last_voice_time = time.time() * 1000
        elif conn.client_have_voice:
            conn.client_voice_stop = True
        return FakeVAD.voice


FAKES = {
    "llm": None,  # set per server
    "tts": FakeTTS,
    "asr": FakeASR,
    "vad": FakeVAD,
}


def register_qa_tools(calls):
    """Server-side tools the fake LLM can call. `calls` records (name, args)."""

    desc = {
        "type": "function",
        "function": {
            "name": "qa_weather",
            "description": "weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": [],
            },
        },
    }

    @register_function("qa_weather", desc, ToolType.WAIT)
    def qa_weather(city="Hà Nội"):
        calls.append(("qa_weather", city))
        return ActionResponse(Action.REQLLM, f"{city}: 25 độ, trời nắng", None)

    desc2 = {
        "type": "function",
        "function": {
            "name": "qa_direct",
            "description": "answers directly",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }

    @register_function("qa_direct", desc2, ToolType.WAIT)
    def qa_direct():
        calls.append(("qa_direct", None))
        return ActionResponse(Action.RESPONSE, "đã xong", "Đã xong nha mày.")

    descs = {
        "type": "function",
        "function": {
            "name": "qa_slow",
            "description": "slow",
            "parameters": {"type": "object", "properties": {"secs": {"type": "number"}}, "required": []},
        },
    }

    @register_function("qa_slow", descs, ToolType.WAIT)
    def qa_slow(secs=2):
        calls.append(("qa_slow", secs))
        time.sleep(float(secs))
        return ActionResponse(Action.REQLLM, "xong việc chậm", None)

    desc3 = {
        "type": "function",
        "function": {
            "name": "qa_boom",
            "description": "raises",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }

    @register_function("qa_boom", desc3, ToolType.WAIT)
    def qa_boom():
        calls.append(("qa_boom", None))
        raise RuntimeError("tool exploded")


# ---------------------------------------------------------------- config

def build_config(port, overrides=None, tmp=None):
    cfg = read_config(os.path.join(ROOT, "config.yaml"))  # tracked file only
    cfg["server"] = {"ip": "127.0.0.1", "port": port, "http_port": 0, "auth_key": "qa",
                     "auth": {"enabled": False}}
    cfg["selected_module"] = {"VAD": "qa", "ASR": "qa", "LLM": "qa", "TTS": "qa",
                              "Memory": "nomem", "Intent": "function_call"}
    cfg["VAD"] = {"qa": {"type": "qa_fake"}}
    cfg["ASR"] = {"qa": {"type": "qa_fake"}}
    cfg["LLM"] = {"qa": {"type": "qa_fake"}}
    cfg["TTS"] = {"qa": {"type": "qa_fake", "output_dir": tmp or tempfile.gettempdir(),
                         "tts_timeout": 2}}
    cfg["Intent"] = {"function_call": {"type": "function_call",
                                       "functions": ["qa_weather", "qa_direct", "qa_boom", "qa_slow", "get_news_bulletin"]}}
    cfg["prompt"] = "Bạn là loa thông minh. Trả lời ngắn bằng tiếng Việt."
    cfg["prompt_template"] = "agent-base-prompt-vi.txt"
    cfg["xiaozhi"]["audio_params"]["sample_rate"] = 16000
    cfg["enable_greeting"] = False
    cfg["wakeup_words"] = ["Alexa"]
    cfg["exit_commands"] = ["tạmbiệt", "thoát"]
    cfg["exit_goodbye_sound"] = False
    cfg["listen_start_sound"] = False
    cfg["thinking_loop_sound"] = False
    cfg["wakeup_awake_sound"] = False
    cfg["enable_wakeup_words_response_cache"] = False
    cfg["close_connection_no_voice_time"] = 60
    cfg["end_prompt"] = {"enable": True, "prompt": "Hãy chào tạm biệt ngắn."}
    cfg["context_providers"] = []
    cfg["plugins"] = {}
    cfg.pop("mcp_endpoint", None)
    cfg["voiceprint"] = {}
    for k, v in (overrides or {}).items():
        cfg[k] = v
    return cfg


# ---------------------------------------------------------------- server

class QAServer:
    def __init__(self, llm, overrides=None, patch_loader=True):
        self.llm = llm
        self.overrides = overrides or {}
        self.port = free_port()
        self.tmp = tempfile.mkdtemp(prefix="qa-e2e-")
        self.tool_calls = []
        self.handlers = []  # every ConnectionHandler the server made
        self._server = None

    async def __aenter__(self):
        import core.connection as conn_mod
        import core.utils.provider_loader as pl
        import core.utils.tts, core.utils.llm, core.utils.asr, core.utils.vad
        import core.utils.intent, core.utils.memory

        NET_ROUTES.clear()
        FakeTTS.spoken = []
        FakeTTS.fail_on = None
        FakeTTS.delay = 0.0
        FakeVAD.voice = False
        FakeASR.text = "xin chào"
        self._orig_load = pl.load_provider
        orig = self._orig_load
        llm = self.llm

        def load(kind, class_name, attr, label, nested):
            if class_name == "qa_fake":
                if kind == "llm":
                    return lambda cfg, *a, **k: llm
                return {"tts": FakeTTS, "asr": FakeASR, "vad": FakeVAD}[kind]
            return orig(kind, class_name, attr, label, nested)

        self._patched = []
        for mod in (core.utils.tts, core.utils.llm, core.utils.asr, core.utils.vad,
                    core.utils.intent, core.utils.memory):
            if hasattr(mod, "load_provider"):
                self._patched.append((mod, mod.load_provider))
                mod.load_provider = load

        # A hello's llm_config would build a real OpenAI client pointed at the house's router:
        # the real allow-list logic runs, but the instance it builds is the fake.
        import core.handle.clientLlmConfig as clc
        self.client_llm_confs = []
        self._orig_create = clc.create_instance

        def fake_create(transport, conf):
            self.client_llm_confs.append(conf)
            return llm

        clc.create_instance = fake_create
        self._clc = clc

        register_qa_tools(self.tool_calls)
        self._saved_registry = dict(all_function_registry)

        from core.websocket_server import WebSocketServer
        self.config = build_config(self.port, self.overrides, self.tmp)
        self.ws_server = WebSocketServer(self.config)

        # record handlers
        orig_init = conn_mod.ConnectionHandler.__init__
        handlers = self.handlers

        def init(h, *a, **k):
            orig_init(h, *a, **k)
            handlers.append(h)

        self._orig_init = orig_init
        conn_mod.ConnectionHandler.__init__ = init
        self._conn_mod = conn_mod
        self._server = await websockets.serve(
            self.ws_server._handle_connection, "127.0.0.1", self.port,
            process_request=self.ws_server._http_response,
        )
        return self

    async def __aexit__(self, *exc):
        self._server.close()
        try:
            await asyncio.wait_for(self._server.wait_closed(), 5)
        except Exception:
            pass
        for h in self.handlers:
            h.stop_event.set()
            try:
                if h.executor:
                    h.executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        self._clc.create_instance = self._orig_create
        self._conn_mod.ConnectionHandler.__init__ = self._orig_init
        for mod, f in self._patched:
            mod.load_provider = f
        shutil.rmtree(self.tmp, ignore_errors=True)

    async def connect(self, hello=None, device_id="aa:bb:cc:00:00:01", hello_wait=True, headers=None):
        dev = Device(f"ws://127.0.0.1:{self.port}/xiaozhi/v1/", device_id, headers)
        await dev.open()
        if hello is not False:
            await dev.hello(hello)
            if hello_wait:
                await dev.expect_welcome()
        return dev


R1_HELLO = {
    "type": "hello",
    "version": 1,
    "transport": "websocket",
    "audio_params": {"format": "opus", "sample_rate": 16000, "channels": 1, "frame_duration": 60},
    "features": {},
    # the R1 sends these fields; private LAN addresses only
    "llm_config": {"base_url": "http://10.25.113.151:20128/v1", "api_key": "x", "model_name": "m"},
    "ha_config": {"base_url": "http://10.25.113.113:8123", "token": "t", "devices": ""},
}


class Device:
    """A websocket client that behaves like the R1's app."""

    def __init__(self, url, device_id, headers=None):
        self.url = url
        self.device_id = device_id
        self.headers = headers or {}
        self.ws = None
        self.inbox = []  # parsed JSON dicts
        self.audio_frames = 0
        self.audio_log = []  # (t, n) per binary frame
        self._reader = None
        self._cv = None
        self.closed = False
        self.close_code = None

    async def open(self):
        self.ws = await websockets.connect(
            self.url, additional_headers={"device-id": self.device_id, "client-id": "qa", **self.headers},
            max_size=None)
        self._cv = asyncio.Condition()
        self._reader = asyncio.create_task(self._read())

    async def _read(self):
        try:
            async for m in self.ws:
                async with self._cv:
                    if isinstance(m, bytes):
                        self.audio_frames += 1
                        self.audio_log.append(time.monotonic())
                    else:
                        try:
                            v = json.loads(m)
                            self.inbox.append(v if isinstance(v, dict) else {"_raw": m})
                        except Exception:
                            self.inbox.append({"_raw": m})
                    self._cv.notify_all()
        except Exception:
            pass
        finally:
            self.closed = True
            try:
                self.close_code = self.ws.close_code
            except Exception:
                pass
            async with self._cv:
                self._cv.notify_all()

    async def send(self, obj):
        await self.ws.send(obj if isinstance(obj, (str, bytes)) else json.dumps(obj))

    async def hello(self, hello=None):
        await self.send(hello if hello is not None else R1_HELLO)

    async def wait_for(self, pred, timeout=8.0, start=0):
        """Wait until pred(inbox) is true; return inbox. Raises TimeoutError with the inbox."""
        deadline = time.monotonic() + timeout
        async with self._cv:
            while not pred(self.inbox):
                left = deadline - time.monotonic()
                if left <= 0 or self.closed and not pred(self.inbox):
                    if self.closed and left > 0:
                        raise ConnectionError(f"closed before condition; inbox={self.brief()}")
                    raise TimeoutError(f"timeout; inbox={self.brief()}")
                try:
                    await asyncio.wait_for(self._cv.wait(), left)
                except asyncio.TimeoutError:
                    pass
        return self.inbox

    def brief(self):
        out = []
        for m in self.inbox:
            if m.get("type") == "tts":
                out.append(f"tts:{m.get('state')}" + (f":{m.get('text')}" if m.get("text") else ""))
            else:
                out.append(m.get("type", "?") + (f":{m.get('text')}" if m.get("text") else ""))
        return out + [f"<{self.audio_frames} audio frames>"]

    def count(self, typ, state=None, since=0):
        return sum(1 for m in self.inbox[since:]
                   if m.get("type") == typ and (state is None or m.get("state") == state))

    async def expect_welcome(self):
        await self.wait_for(lambda ib: any(m.get("type") == "hello" for m in ib))

    async def say(self, text, mode="manual"):
        await self.send({"type": "listen", "mode": mode, "state": "detect", "text": text})

    async def abort(self):
        await self.send({"type": "abort"})

    async def until_tts_stop(self, since=0, timeout=10.0, nth=1):
        """Wait for the nth tts:stop after index `since` of the inbox; return the new messages."""
        await self.wait_for(lambda ib: self.count("tts", "stop", since) >= nth, timeout)
        return self.inbox[since:]

    def texts_spoken(self, since=0):
        return [m.get("text") for m in self.inbox[since:]
                if m.get("type") == "tts" and m.get("state") == "sentence_start"]

    async def wait_closed(self, timeout=10.0):
        deadline = time.monotonic() + timeout
        while not self.closed and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        return self.closed

    async def close(self):
        try:
            await self.ws.close()
        except Exception:
            pass
        if self._reader:
            self._reader.cancel()


def run(coro, timeout=60):
    """Run a test coroutine; leave nothing behind (threads are daemons, server closed in __aexit__)."""
    async def main():
        return await asyncio.wait_for(coro, timeout)
    return asyncio.run(main())


def opus_silence(n=1, sample_rate=16000):
    """n opus packets of 60 ms silence, the shape the R1 sends."""
    import opuslib_next
    enc = opuslib_next.Encoder(sample_rate, 1, opuslib_next.APPLICATION_VOIP)
    pcm = b"\x00\x00" * int(sample_rate * 0.06)
    return [enc.encode(pcm, int(sample_rate * 0.06)) for _ in range(n)]


def run_all(tests, timeout=60):
    """Run each async test; print ok/FAIL; exit non-zero if any failed (the gate reads the exit code)."""
    failed = []
    for t in tests:
        try:
            run(t(), timeout=timeout)
            print("ok", t.__name__)
        except BaseException as e:  # noqa
            import traceback
            traceback.print_exc()
            print("FAIL", t.__name__, type(e).__name__, e)
            failed.append(t.__name__)
    if failed:
        sys.exit(f"failed: {failed}")
