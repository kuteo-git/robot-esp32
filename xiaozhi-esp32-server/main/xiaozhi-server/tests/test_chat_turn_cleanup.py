import os, sys, queue
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core.connection import ConnectionHandler
from core.utils.dialogue import Dialogue
from core.providers.tts.dto.dto import SentenceType


class _Logger:
    def bind(self, **kw):
        return self

    def error(self, *a, **kw):
        pass


class _TTS:
    def __init__(self):
        self.stopped = False
        self.tts_text_queue = queue.Queue()

    def stop_thinking_loop(self):
        self.stopped = True


class _ConnOK:
    def __init__(self):
        self.tts = _TTS()
        self.sentence_id = None

    def chat(self, query, sentence_id=None):
        self.sentence_id = sentence_id
        return "ok:" + query


class _ConnSuperseded(_ConnOK):
    def chat(self, query, sentence_id=None):
        self.sentence_id = "newer turn"
        return None


class _ConnRaise:
    _end_turn_with_error = ConnectionHandler._end_turn_with_error

    def __init__(self):
        self.tts = _TTS()
        self.logger = _Logger()
        self.config = {}
        self.dialogue = Dialogue()
        self.sentence_id = None

    def chat(self, query, sentence_id=None):
        self.sentence_id = sentence_id
        raise RuntimeError("boom")


def run():
    ok = _ConnOK()
    result = ConnectionHandler.chat_turn(ok, "hi")
    assert result == "ok:hi"
    assert ok.tts.stopped is True, "stop_thinking_loop must run on normal return"

    old = _ConnSuperseded()
    ConnectionHandler.chat_turn(old, "hi")
    assert old.tts.stopped is False, "a superseded turn must not stop the newer turn's thinking sound"

    bad = _ConnRaise()
    assert ConnectionHandler.chat_turn(bad, "hi") is None
    assert bad.tts.stopped is True, "stop_thinking_loop must run even when chat() raises"
    last = bad.tts.tts_text_queue.queue[-1]
    assert last.sentence_type == SentenceType.LAST, "a turn whose chat() raised must still close"

    print("ALL chat_turn cleanup TESTS PASSED")


if __name__ == "__main__":
    run()
