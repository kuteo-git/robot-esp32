"""QA of the music start hook in the real TTS text thread (core/providers/tts/base.py).

A song is started by a message on the text queue whose `on_reached` runs when the thread gets to
it. Two things the household hears depend on that: the song never sounds over its own
announcement, so the announcement is synthesized first; and a start dropped by the wake word (the
whole queue is skipped while the device listens) never starts, so the song does not play over the
question.

Run: services/.venv-xiaozhi/bin/python tests/test_tts_on_reached.py
"""

import os, sys, threading, time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.providers.tts.base import TTSProviderBase
from core.providers.tts.dto.dto import TTSMessageDTO, SentenceType, ContentType


class _Conn:
    def __init__(self):
        self.stop_event = threading.Event()
        self.client_abort = False
        self.sentence_id = "s1"
        self.text_only = False


class _TTS(TTSProviderBase):
    def __init__(self):
        super().__init__({}, delete_audio_file=False)
        self.events = []

    async def text_to_speak(self, text, output_file):
        pass

    def to_tts_stream(self, text, opus_handler=None):
        self.events.append(("said", text))


def _run(messages, abort=False):
    tts, conn = _TTS(), _Conn()
    tts.conn = conn
    conn.client_abort = abort
    for m in messages:
        tts.tts_text_queue.put(m)
    thread = threading.Thread(target=tts.tts_text_priority_thread, daemon=True)
    thread.start()
    deadline = time.monotonic() + 3
    while not tts.tts_text_queue.empty() and time.monotonic() < deadline:
        time.sleep(0.02)
    time.sleep(0.2)
    conn.stop_event.set()
    thread.join(3)
    return tts.events


def _turn(on_reached):
    return [
        TTSMessageDTO(sentence_id="s1", sentence_type=SentenceType.FIRST, content_type=ContentType.ACTION),
        TTSMessageDTO(sentence_id="s1", sentence_type=SentenceType.MIDDLE, content_type=ContentType.TEXT,
                      content_detail="Mở bài Ru Con của Phi Nhung"),
        TTSMessageDTO(sentence_id="s1", sentence_type=SentenceType.MIDDLE, content_type=ContentType.ACTION,
                      on_reached=on_reached),
    ]


def test_the_song_starts_after_its_announcement_has_been_said():
    log = []
    events = _run(_turn(lambda: log.append("music")))
    assert log == ["music"], log
    said = [e for e in events if e[0] == "said"]
    assert said and "Ru Con" in said[-1][1], f"the announcement was said first: {events}"


def test_a_start_dropped_by_the_wake_word_never_starts():
    log = []
    _run(_turn(lambda: log.append("music")), abort=True)
    assert log == [], "a song started over the question"


def test_a_start_from_a_turn_that_has_ended_never_starts():
    log = []
    messages = _turn(lambda: log.append("music"))
    for m in messages:
        m.sentence_id = "old"
    _run(messages)
    assert log == [], "a song from a finished turn started"


def run():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {name}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    run()
