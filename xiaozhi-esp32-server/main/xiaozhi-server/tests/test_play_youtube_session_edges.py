"""A play session's edges: what one session leaves behind must not reach the session after it.

- A session taken over while it measured its song (ffprobe, up to 15 s) used to start that song
  anyway: its start reached the TTS text thread under the same turn, and the outgoing song's
  frames went into the audio queue beside the new one's, while `_yt_where` pointed a spoken
  "tua tới thêm" at the dead song.
- A seek left unconsumed (a phone's scrub that landed as a song ended, a spoken seek whose
  question ended in "next") was applied to the first song of the next session: myTube's next
  song started minutes in.

Run: services/.venv-xiaozhi/bin/python tests/test_play_youtube_session_edges.py
"""

import os, sys, asyncio

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from plugins_func.functions import play_youtube
from test_turn_guard_cleanup import FakeConn

SONG = {"video_id": "abc", "title": "Song", "source": "mytube", "audio_url": "http://mac:8180/api/videos/abc/audio"}


def _run(conn, track_length, wait_song):
    seen = {"started": []}
    names = ("_track_length", "_start_song", "_wait_song", "_interrupt_device_audio", "_music_cache_dir")
    saved = {n: getattr(play_youtube, n) for n in names}

    def _start_song(conn, player, track):
        seen["started"].append(track.key)
        return play_youtube._Start(player, track)

    async def _interrupt(conn):
        pass

    play_youtube._track_length = track_length
    play_youtube._start_song = _start_song
    play_youtube._wait_song = wait_song
    play_youtube._interrupt_device_audio = _interrupt
    play_youtube._music_cache_dir = lambda conn: "/tmp"
    try:
        asyncio.run(play_youtube._play_queue(conn, [dict(SONG)]))
    finally:
        for n, v in saved.items():
            setattr(play_youtube, n, v)
    return seen


def test_a_session_taken_over_while_it_measured_its_song_starts_nothing():
    conn = FakeConn(intent_type="function_call")

    def taken_over_meanwhile(source):
        conn._yt_session = "the next session"
        return 200

    async def wait_song(conn, session, start, song, full_dur, preload=None):
        return "stop", 0

    seen = _run(conn, taken_over_meanwhile, wait_song)
    assert seen["started"] == [], f"the outgoing session started {seen['started']} over the new one"
    assert getattr(conn, "_yt_where", None) is None, "a spoken seek would count from the dead song"


def test_a_seek_left_by_the_last_session_does_not_move_the_next_one():
    conn = FakeConn(intent_type="function_call")
    conn._yt_seek_to = 230
    pending = []

    async def wait_song(conn, session, start, song, full_dur, preload=None):
        pending.append(getattr(conn, "_yt_seek_to", None))
        return "next", 0

    _run(conn, lambda source: 200, wait_song)
    assert pending == [None], f"the new song would replay from {pending}"


def run():
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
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
    total = len(tests)
    print(f"\n{passed}/{total} tests passed")
    if passed != total:
        raise SystemExit(f"{total - passed} test(s) failed")


if __name__ == "__main__":
    run()
