"""Tests for songs cast from myTube (source == "mytube").

myTube's cast service hands the R1 one song at a time, each carrying an `audio_url` on the
household's own server. Such a song is played straight from that URL (not through pytube, and
not downloaded first), never announced, and a
myTube session must never top itself up with YouTube's related songs: myTube owns the queue and
sends the next song itself when this one ends. A voice-started session keeps both behaviours.

Run: services/.venv-xiaozhi/bin/python tests/test_play_youtube_mytube.py
"""

import os, sys, asyncio

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from plugins_func.functions import play_youtube
from test_turn_guard_cleanup import FakeConn


class _NoNetwork:
    calls = []

    def __call__(self, url, **kw):
        self.calls.append(url)
        raise AssertionError(f"a cast must not be downloaded, asked for {url}")


SONG = {"video_id": "abc123", "title": "Song", "source": "mytube",
        "audio_url": "http://mac:8180/api/videos/abc123/audio"}


def test_a_cast_is_played_from_its_audio_url_without_a_download():
    """2026-12-07: a two-hour cast waited 42 s (download, then mp3 conversion) for its first sound."""
    orig, play_youtube.requests.get = play_youtube.requests.get, _NoNetwork()
    try:
        assert play_youtube._fetch(dict(SONG), "/tmp") == SONG["audio_url"]
    finally:
        play_youtube.requests.get = orig


def _run_queue(songs):
    """Play `songs` through _play_queue with everything external stubbed, and record which
    fetchers ran, whether related songs were asked for, and what the player was started on."""
    seen = {"download": [], "related": 0, "started": []}
    names = ("_download", "_related", "_track_length", "_start_song", "_wait_song",
             "_interrupt_device_audio", "_music_cache_dir")
    saved = {n: getattr(play_youtube, n) for n in names}

    def _download(video_id, cache_dir):
        seen["download"].append(video_id)
        return f"/tmp/{video_id}.mp3"

    def _related(video_id, limit=None):
        seen["related"] += 1
        return []

    def _start_song(conn, player, track):
        seen["started"].append((track.source, track.start_s))
        return play_youtube._Start(player, track)

    async def _wait_song(conn, session, start, song, full_dur, preload=None):
        return ("done", full_dur)

    async def _interrupt(conn):
        pass

    play_youtube._download = _download
    play_youtube._related = _related
    play_youtube._track_length = lambda source: 200
    play_youtube._start_song = _start_song
    play_youtube._wait_song = _wait_song
    play_youtube._interrupt_device_audio = _interrupt
    play_youtube._music_cache_dir = lambda conn: "/tmp"
    conn = FakeConn(intent_type="function_call")
    try:
        asyncio.run(play_youtube._play_queue(conn, songs))
    finally:
        for n, v in saved.items():
            setattr(play_youtube, n, v)
    return seen, conn


def test_a_mytube_session_never_asks_for_related_songs():
    seen, _ = _run_queue([dict(SONG)])
    assert seen["related"] == 0, f"related asked {seen['related']} time(s)"
    assert seen["started"] == [(SONG["audio_url"], 0)], seen
    assert seen["download"] == [], "a mytube song must not go through pytube"


def test_a_voice_session_still_tops_up_with_related_songs():
    seen, _ = _run_queue([{"video_id": "voice1", "title": "Voice"}])
    assert seen["related"] >= 1, "voice playback lost its endless related-song queue"
    assert seen["download"] == ["voice1"], seen


def test_a_seek_starts_a_mytube_song_at_that_second():
    seen, _ = _run_queue([dict(SONG, _seek=60)])
    assert seen["started"] == [(SONG["audio_url"], 60)], seen["started"]


def test_silent_mytube_song_is_not_announced():
    _, conn = _run_queue([dict(SONG, _silent=True)])
    assert conn.tts.stored_text == [], conn.tts.stored_text


def test_a_cast_is_never_announced():
    """Whoever cast it holds the phone that shows it, and the song now starts at once."""
    _, conn = _run_queue([dict(SONG, _silent=False)])
    assert conn.tts.stored_text == [], conn.tts.stored_text


def test_a_voice_request_is_still_announced():
    _, conn = _run_queue([{"video_id": "voice1", "title": "Voice"}])
    assert [t for _, t in conn.tts.stored_text if "Mở bài Voice" in t], conn.tts.stored_text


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
    if passed == total:
        print("ALL play_youtube mytube TESTS PASSED")
    else:
        raise SystemExit(f"{total - passed} test(s) failed")


if __name__ == "__main__":
    run()
