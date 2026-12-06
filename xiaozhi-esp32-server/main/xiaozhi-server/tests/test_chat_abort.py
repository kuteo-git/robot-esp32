"""An aborted or superseded LLM stream lets go of its chat thread at once.

client_abort was only looked at when the next LLM chunk arrived. A stalled stream (OmniRoute
overloaded) held its chat thread for the whole read timeout (300 s by default), barge-in or not;
the session has five such threads, so a few retries left the speaker dead until the idle close.

And a barge-in followed at once by a new question reset client_abort before the old thread saw
it: the old turn streamed its whole answer and wrote it into the dialogue after the new question,
and its exit stopped the new turn's thinking sound.

Run: services/.venv-xiaozhi/bin/python tests/test_chat_abort.py
"""

import os, sys, time, queue, asyncio, threading

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.connection import ConnectionHandler
from core.utils.dialogue import Dialogue, Message
from core.providers.tts.dto.dto import SentenceType
from core.providers.llm.openai.openai import LLMProvider


class _Logger:
    def bind(self, **kw):
        return self

    def debug(self, *a, **kw):
        pass

    info = warning = error = debug


class _TTS:
    def __init__(self):
        self.tts_text_queue = queue.Queue()
        self.stops = 0

    def store_tts_text(self, sid, text):
        pass

    def start_thinking_loop(self):
        pass

    def stop_thinking_loop(self):
        self.stops += 1


class _StallingLLM:
    """Sends one chunk, then stalls until released, then sends the rest."""

    def __init__(self):
        self.first_sent = threading.Event()
        self.release = threading.Event()
        self.closed = threading.Event()

    def response(self, session_id, dialogue, **kw):
        try:
            yield "Câu đầu. "
            self.first_sent.set()
            self.release.wait(10)
            yield "Phần còn lại của câu trả lời cũ."
        finally:
            self.closed.set()


def _conn(llm, loop):
    conn = object.__new__(ConnectionHandler)
    conn.turn_lock = threading.Lock()
    conn.spoken = (None, [])
    conn.logger = _Logger()
    conn.dialogue = Dialogue()
    conn.dialogue.put(Message(role="system", content="sys"))
    conn.tts = _TTS()
    conn.llm = llm
    conn.func_handler = None
    conn.intent_type = "nointent"
    conn.memory = None
    conn.session_id = "sid"
    conn.config = {}
    conn.loop = loop
    conn.client_abort = False
    conn.features = {"emoji": False}
    conn.sentence_id = None
    return conn


def _start_loop():
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return loop


def test_abort_frees_a_stalled_stream(loop):
    llm = _StallingLLM()
    conn = _conn(llm, loop)
    t = threading.Thread(target=conn.chat_turn, args=("kể chuyện",), daemon=True)
    t.start()
    assert llm.first_sent.wait(5)
    conn.client_abort = True
    t.join(1.5)
    stuck = t.is_alive()
    llm.release.set()
    assert not stuck, "an aborted turn stayed in the stalled stream read"
    assert llm.closed.wait(2), "the abandoned stream was never closed"
    print("  abort frees the chat thread from a stalled stream; the stream is closed")


def test_superseded_turn_stops_and_writes_nothing(loop):
    llm = _StallingLLM()
    conn = _conn(llm, loop)
    t = threading.Thread(target=conn.chat_turn, args=("câu một",), daemon=True)
    t.start()
    assert llm.first_sent.wait(5)
    stops_before = conn.tts.stops
    # barge-in, then a new question: abort, reset, and the new turn takes over
    conn.client_abort = True
    conn.client_abort = False
    conn.sentence_id = "B"
    conn.dialogue.put(Message(role="user", content="câu hai"))
    llm.release.set()
    t.join(3)
    assert not t.is_alive()
    texts = [m.content for m in conn.dialogue.dialogue if m.role == "assistant"]
    assert not any("còn lại" in (x or "") for x in texts), f"old answer written after the new question: {texts}"
    assert conn.dialogue.dialogue[-1].content == "câu hai", [m.content for m in conn.dialogue.dialogue]
    assert conn.tts.stops == stops_before, "the old turn stopped the new turn's thinking sound"
    print("  a superseded turn stops streaming, writes nothing, leaves the new turn's sound alone")


def test_default_llm_timeout_is_bounded():
    llm = LLMProvider({"model_name": "m", "base_url": "http://127.0.0.1:9/v1", "api_key": "k"})
    read = llm.client.timeout.read
    assert read is not None and read <= 60, f"default read timeout is {read}s"
    print(f"  default LLM read timeout {read}s")


if __name__ == "__main__":
    loop = _start_loop()
    test_abort_frees_a_stalled_stream(loop)
    test_superseded_turn_stops_and_writes_nothing(loop)
    test_default_llm_timeout_is_bounded()
    print("ALL chat_abort TESTS PASSED")
