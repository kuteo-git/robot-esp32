"""Seeking by voice ("tua tới phút 3") and the server's own music files, on the streaming player.

Saying the wake word stops the song before the request is heard, so a spoken seek always arrives
while the loop waits out a question: the song must come back at the asked place, not two seconds
before where it was stopped, and as soon as the answer has been said. "Forward" and "back" count
from where the song was when it was stopped.

Run: services/.venv-xiaozhi/bin/python tests/test_play_youtube_seek.py
"""

import os, sys, time, asyncio, queue

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from plugins_func.functions import play_youtube, play_music
from test_play_youtube_prefetch import _run, song
from test_turn_guard_cleanup import FakeConn


def _asked(direction, seconds, here=None):
    """`during` for _run: the first song is interrupted, and the question was a seek."""
    replies = []

    def during(conn, vid, n):
        if n != 1:
            return None
        if here is not None:
            conn._yt_where = lambda: here
        replies.append(play_youtube.play_youtube_seek(conn, seconds, direction).response)
        return "interrupt"

    return during, replies


def test_a_seek_asked_for_plays_the_song_from_there():
    during, replies = _asked("to", 180)
    rec = _run([song(v) for v in "abc"], during)
    assert rec["played"] == ["/tmp/a.mp3", "/tmp/a.mp3@180", "/tmp/b.mp3", "/tmp/c.mp3"], rec["played"]
    assert replies == ["Ừ tua tới phút 3 nha"], replies


def test_forward_and_back_count_from_where_the_song_was_stopped():
    during, _ = _asked("forward", 30, here=100.4)
    assert _run([song("a")], during)["played"] == ["/tmp/a.mp3", "/tmp/a.mp3@130"]
    during, _ = _asked("back", 300, here=100.4)
    assert _run([song("a")], during)["played"] == ["/tmp/a.mp3", "/tmp/a.mp3"], "never before the start"


def test_a_seek_with_no_music_says_so_and_seeks_nothing():
    conn = FakeConn(intent_type="function_call")
    conn._yt_session = None
    reply = play_youtube.play_youtube_seek(conn, 60, "to")
    assert reply.response == "Đang có nhạc đâu mà tua", reply.response
    assert getattr(conn, "_yt_seek_to", None) is None


def _quiet_conn(session):
    conn = FakeConn(intent_type="function_call")
    conn._yt_session = session
    conn._yt_skip = 0
    conn.client_abort = False
    conn.client_is_speaking = False
    conn.tts.tts_text_queue = queue.Queue()
    return conn


def test_after_a_seek_the_music_comes_back_once_the_answer_is_said():
    conn = _quiet_conn(1.0)
    conn._yt_seek_to = 180
    began = time.monotonic()
    assert asyncio.run(play_youtube._wait_qa_done(conn, 1.0)) == "resume"
    assert time.monotonic() - began < 1.5, "a seek does not wait out the quiet after an answer"


def test_after_any_other_question_the_music_waits_for_quiet():
    conn = _quiet_conn(1.0)

    async def waits():
        try:
            await asyncio.wait_for(play_youtube._wait_qa_done(conn, 1.0), 2.5)
            return False
        except asyncio.TimeoutError:
            return True

    assert asyncio.run(waits()), "a plain question still waits QA_IDLE seconds before the music"


def test_a_file_from_the_music_folder_streams_from_its_path_with_nothing_related_after_it():
    asked = []

    def related(vid, limit=None):
        asked.append(vid)
        return [song("r")]

    local = {"video_id": "local:/music/Ru con.mp3", "title": "Ru con", "audio_url": "/music/Ru con.mp3", "source": "local"}
    rec = _run([local], related=related)
    assert rec["played"] == ["/music/Ru con.mp3"], rec["played"]
    assert rec["fetched"] == [], "a file is not downloaded"
    assert asked == [], "nothing on YouTube is related to a file"


def test_play_music_hands_the_file_to_the_queue_loop():
    played = []

    async def fake(conn, path):
        played.append(path)

    saved = play_music.play_local_song
    play_music.play_local_song = fake
    play_music.MUSIC_CACHE.update({"music_dir": "/tmp", "music_files": ["x.mp3"]})
    try:
        open("/tmp/x.mp3", "wb").close()
        asyncio.run(play_music.play_local_music(FakeConn(intent_type="function_call"), specific_file="x.mp3"))
    finally:
        play_music.play_local_song = saved
    assert played == ["/tmp/x.mp3"], played


def test_a_song_whose_start_is_never_reached_does_not_hold_the_music_for_ever():
    """The start rides the TTS text queue; a turn that ended under it drops it, and the loop used to
    wait in silence until somebody said stop."""
    conn = _quiet_conn(1.0)
    conn._yt_seek_to = None
    conn._yt_web_paused = False
    saved, play_youtube.START_TIMEOUT_S = play_youtube.START_TIMEOUT_S, 1
    player = play_youtube.MusicPlayer(lambda f: None, lambda p: p, 8000)
    start = play_youtube._Start(player, play_youtube.Track("a", "/nowhere.mp3"))
    try:
        status, _ = asyncio.run(asyncio.wait_for(
            play_youtube._wait_song(conn, 1.0, start, song("a"), 200), 5))
    finally:
        play_youtube.START_TIMEOUT_S = saved
        player.close()
    assert status == "failed", status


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
