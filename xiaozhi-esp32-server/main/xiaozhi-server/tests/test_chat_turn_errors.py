"""A chat turn that fails must still end: an error line spoken, then LAST.

The R1 is told "tts start" before the LLM is asked. If the turn then fails without a LAST the
speaker sits in "answering" in silence, and the dialogue keeps an unanswered user message, so
the next question goes to the LLM as a user,user pair.

Failures covered: the memory lookup raising before the LLM is asked; the LLM failing on its
first chunk (OmniRoute 500); a raise outside every try in chat(); a tool answering RESPONSE with
neither response nor result.

Run: services/.venv-xiaozhi/bin/python tests/test_chat_turn_errors.py
"""

import os, sys, queue, asyncio, threading
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.connection import ConnectionHandler
from core.utils.dialogue import Dialogue, Message
from core.providers.tts.base import TTSProviderBase
from core.providers.tts.dto.dto import SentenceType
from plugins_func.register import Action, ActionResponse

ERROR_LINE = "Đầu tao lag xíu rồi, mày hỏi lại phát nha"


class _FakeLogger:
    def bind(self, **kw):
        return self

    def debug(self, *a, **kw):
        pass

    info = warning = error = debug


class _FakeTTS:
    def __init__(self):
        self.tts_text_queue = queue.Queue()
        self.thinking_stopped = False

    tts_one_sentence = TTSProviderBase.tts_one_sentence

    def store_tts_text(self, sentence_id, text):
        pass

    def start_thinking_loop(self):
        pass

    def stop_thinking_loop(self):
        self.thinking_stopped = True

    def drain(self):
        items = []
        while not self.tts_text_queue.empty():
            items.append(self.tts_text_queue.get_nowait())
        return items


class _Memory:
    async def query_memory(self, query):
        raise ValueError("bad escape \\u at position 3")


class _FailingLLM:
    def response_with_functions(self, session_id, dialogue, functions=None):
        raise RuntimeError("Error code: 500 - upstream overloaded")
        yield  # a generator, like the openai provider: the error comes on the first chunk


class _ToolLLM:
    def __init__(self):
        self.calls = 0

    def response_with_functions(self, session_id, dialogue, functions=None):
        self.calls += 1
        yield None, [SimpleNamespace(index=0, id="c1", function=SimpleNamespace(name="mute", arguments="{}"))]


class _Handler:
    def __init__(self, result=None, raise_on_functions=False):
        self.result = result
        self.raise_on_functions = raise_on_functions

    def get_functions(self):
        if self.raise_on_functions:
            raise KeyError("functions")
        return []

    async def handle_llm_function_call(self, conn, data):
        return self.result


def _make_conn(llm, handler, loop, memory=None):
    conn = object.__new__(ConnectionHandler)
    conn.turn_lock = threading.Lock()
    conn.spoken = (None, [])
    conn.logger = _FakeLogger()
    conn.dialogue = Dialogue()
    conn.dialogue.put(Message(role="system", content="sys"))
    conn.tts = _FakeTTS()
    conn.llm = llm
    conn.func_handler = handler
    conn.intent_type = "function_call"
    conn.memory = memory
    conn.session_id = "sid"
    conn.config = {"system_error_response": ERROR_LINE}
    conn.loop = loop
    conn.client_abort = False
    conn.features = {"emoji": False}
    conn.read_config_from_api = False
    conn.sentence_id = None
    return conn


def _start_loop():
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return loop


def _assert_turn_ended_with_error(conn, label):
    items = conn.tts.drain()
    kinds = [i.sentence_type for i in items]
    texts = "".join(i.content_detail or "" for i in items if i.sentence_type == SentenceType.MIDDLE)
    assert kinds and kinds[0] == SentenceType.FIRST, f"{label}: no FIRST: {kinds}"
    assert kinds[-1] == SentenceType.LAST, f"{label}: turn never closed: {kinds}"
    assert ERROR_LINE in texts, f"{label}: the user heard no error line: {texts!r}"
    assert len({i.sentence_id for i in items}) == 1, f"{label}: items under more than one turn"
    roles = [m.role for m in conn.dialogue.dialogue]
    assert roles[-1] == "assistant", f"{label}: dialogue ends unanswered: {roles}"
    assert conn.tts.thinking_stopped, f"{label}: thinking sound left running"


def test_memory_lookup_fails(loop):
    conn = _make_conn(_FailingLLM(), _Handler(), loop, memory=_Memory())
    conn.chat_turn("mấy giờ rồi")
    _assert_turn_ended_with_error(conn, "memory raises")
    print("  memory lookup fails: error spoken, turn closed")


def test_llm_fails_on_first_chunk(loop):
    conn = _make_conn(_FailingLLM(), _Handler(), loop)
    conn.chat_turn("mấy giờ rồi")
    _assert_turn_ended_with_error(conn, "LLM 500")
    print("  LLM fails: error spoken, turn closed")


def test_unexpected_raise_in_chat(loop):
    conn = _make_conn(_FailingLLM(), _Handler(raise_on_functions=True), loop)
    raised = None
    try:
        conn.chat_turn("mấy giờ rồi")
    except Exception as e:
        raised = e
    assert raised is None, f"chat_turn let {type(raised).__name__} out; nobody closes the turn"
    _assert_turn_ended_with_error(conn, "raise outside try")
    print("  unexpected raise: error spoken, turn closed")


def test_tool_response_without_text(loop):
    handler = _Handler(ActionResponse(action=Action.RESPONSE, result=None, response=None))
    conn = _make_conn(_ToolLLM(), handler, loop)
    conn.chat_turn("tắt tiếng")
    kinds = [i.sentence_type for i in conn.tts.drain()]
    assert kinds[-1] == SentenceType.LAST, f"tool without text: turn never closed: {kinds}"
    print("  tool answers without text: turn closed")


def test_superseded_failure_is_silent(loop):
    """A turn that fails after the user already started a new one must not speak into it."""

    class _LateFail:
        def response_with_functions(self, session_id, dialogue, functions=None):
            conn.sentence_id = "B"
            raise KeyError("late")
            yield

    conn = _make_conn(None, _Handler(raise_on_functions=False), loop)
    conn.llm = _LateFail()
    conn.chat_turn("câu cũ")
    under_b = [i for i in conn.tts.drain() if i.sentence_id == "B"]
    assert not under_b, f"old turn's failure wrote under the new turn: {under_b}"
    print("  superseded failure: nothing under the new turn")


if __name__ == "__main__":
    loop = _start_loop()
    test_memory_lookup_fails(loop)
    test_llm_fails_on_first_chunk(loop)
    test_unexpected_raise_in_chat(loop)
    test_tool_response_without_text(loop)
    test_superseded_failure_is_silent(loop)
    print("ALL chat_turn_errors TESTS PASSED")
