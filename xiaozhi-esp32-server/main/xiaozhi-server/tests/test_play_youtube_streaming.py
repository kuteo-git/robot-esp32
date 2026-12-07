"""End to end inside the server: a cast song is read by ffmpeg as it plays and its frames reach
the device's audio queue, with no download in between.

Nothing here is stubbed between the play loop and the audio queue: the real _start_song puts the
start in the TTS text queue, a stand-in for the TTS text thread reaches it the way
tts_text_priority_thread does (core/providers/tts/base.py), the real player encodes Opus, and
the frames land in tts_audio_queue tagged with the turn they belong to.

Run: services/.venv-xiaozhi/bin/python tests/test_play_youtube_streaming.py
"""

import asyncio
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from core.providers.tts.dto.dto import SentenceType
from plugins_func.functions import play_youtube
from test_turn_guard_cleanup import FakeConn

RATE = 16000
PCM_FRAME = int(RATE * 0.06) * 2


def tone(seconds):
    path = os.path.join(tempfile.mkdtemp(), "tone.m4a")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
                    "-c:a", "aac", path], check=True)
    return path


def cast(vid, path):
    return {"video_id": vid, "title": vid, "source": "mytube", "audio_url": path}


def _conn():
    conn = FakeConn(intent_type="function_call")
    conn.sample_rate = RATE
    conn.audio_format = "opus"
    conn.stop_event = threading.Event()
    conn.tts.tts_text_queue = queue.Queue()
    conn.tts.tts_audio_queue = queue.Queue()
    conn.clear_queues = lambda: _drain(conn.tts.tts_audio_queue)
    return conn


def _drain(q):
    """What ConnectionHandler.clear_queues does to the audio queue."""
    while not q.empty():
        q.get_nowait()


def _text_thread(conn, stop):
    """Reaches each queued message the way the TTS text thread does: an on_reached is called."""
    while not stop.is_set():
        try:
            message = conn.tts.tts_text_queue.get(timeout=0.05)
        except queue.Empty:
            continue
        if message.sentence_id == conn.sentence_id and getattr(message, "on_reached", None):
            message.on_reached()


def _play(conn, songs, during=None):
    stop = threading.Event()
    worker = threading.Thread(target=_text_thread, args=(conn, stop), daemon=True)
    worker.start()
    saved = play_youtube._push_queue

    async def _nothing(*a):
        pass

    play_youtube._push_queue = _nothing
    if during:
        threading.Thread(target=during, args=(conn,), daemon=True).start()
    began = time.monotonic()
    try:
        asyncio.run(asyncio.wait_for(play_youtube._play_queue(conn, songs), 30))
    finally:
        play_youtube._push_queue = saved
        stop.set()
    frames = []
    while not conn.tts.tts_audio_queue.empty():
        frames.append(conn.tts.tts_audio_queue.get_nowait())
    return frames, time.monotonic() - began


def _now_playing(conn, state):
    return [m for m in conn.websocket.messages
            if isinstance(m, dict) and m.get("type") == "media_now_playing" and m.get("state") == state]


def test_a_cast_plays_every_frame_from_its_url_in_its_turn():
    conn = _conn()
    frames, took = _play(conn, [cast("t1", tone(1.5))])
    assert 24 <= len(frames) <= 26, f"1.5 s is 25 frames of 60 ms, got {len(frames)}"
    assert all(f[0] is SentenceType.MIDDLE and f[3] == conn.sentence_id for f in frames)
    assert all(0 < len(f[1]) < PCM_FRAME for f in frames), "frames go out as Opus, not PCM"
    # The loop moves on once the last frame is handed over, the player's one-second lead before
    # it is heard, so the next song follows without a gap.
    assert 0.4 <= took <= 1.2, f"paced as it plays, less the lead; took {took:.2f}s"
    assert _now_playing(conn, "playing") and _now_playing(conn, "stopped")


def test_the_first_sound_does_not_wait_for_the_whole_song():
    conn = _conn()
    first = {}

    def watch(conn):
        began = time.monotonic()
        while time.monotonic() - began < 10:
            if not conn.tts.tts_audio_queue.empty():
                first["at"] = time.monotonic() - began
                return
            time.sleep(0.01)

    _play(conn, [cast("long", tone(4))], during=watch)
    assert first.get("at", 99) < 1.0, f"first frame after {first.get('at')}s"


def test_a_skip_cuts_the_song_and_plays_the_next_whole():
    conn = _conn()

    def skip(conn):
        time.sleep(0.8)
        conn._yt_skip = 1

    frames, _ = _play(conn, [cast("a", tone(3)), cast("b", tone(1.2))], during=skip)
    # AAC pads its last block, so 1.2 s decodes to 20 or 21 frames; a's lead alone would be 16.
    assert 20 <= len(frames) <= 21, f"nothing of a after the skip, then b's 20 frames; got {len(frames)}"


def run():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print(f"  PASS  {name}")
        except AssertionError as e:
            print(f"  FAIL  {name}: {e}")
        except Exception as e:
            print(f"  ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(tests)} tests passed")
    if passed == len(tests):
        print("ALL play_youtube streaming TESTS PASSED")
    else:
        raise SystemExit(f"{len(tests) - passed} test(s) failed")


if __name__ == "__main__":
    run()
