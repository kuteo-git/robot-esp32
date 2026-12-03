"""pytube_player's queue: next/previous wrap round, shuffling keeps the song playing, "off" stops at
the end, and a song that left the speaker early was stopped rather than finished.

Run: python3 services/tests/test_pytube_player_queue.py
"""
import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../ha/custom_components/pytube_player")))
from playqueue import PlayQueue, Track, finished, tracks_from_playlist  # noqa: E402


def _tracks(n):
    return [Track(f"id{i}", f"Song {i}", "", 200, "") for i in range(n)]


def test_next_and_previous_wrap_round():
    q = PlayQueue(_tracks(3), shuffle=False, start=0)
    q.step(-1)
    assert q.index == 2, q.index
    q.step(1)
    assert q.index == 0, q.index


def test_repeat_off_stops_after_the_last_song():
    q = PlayQueue(_tracks(2), shuffle=False, start=1)
    assert q.advance("off") is False
    assert q.index == 1


def test_repeat_all_goes_back_to_the_first_song():
    q = PlayQueue(_tracks(2), shuffle=False, start=1)
    assert q.advance("all") is True
    assert q.index == 0


def test_repeat_one_plays_the_same_song_again():
    q = PlayQueue(_tracks(3), shuffle=False, start=1)
    assert q.advance("one") is True
    assert q.index == 1


def test_shuffle_keeps_the_song_playing_and_visits_every_song():
    q = PlayQueue(_tracks(20), shuffle=False, start=7, rng=random.Random(1))
    q.set_shuffle(True)
    assert q.index == 7
    assert sorted(q.order) == list(range(20))
    assert q.order != list(range(20))
    q.set_shuffle(False)
    assert q.index == 7 and q.order == list(range(20))


def test_upcoming_starts_at_the_current_song_and_wraps():
    q = PlayQueue(_tracks(4), shuffle=False, start=2)
    assert q.upcoming(3) == [2, 3, 0]
    assert q.upcoming(10) == [2, 3, 0, 1]


def test_jump_to_a_song_moves_the_queue_there():
    q = PlayQueue(_tracks(5), shuffle=True, start=0, rng=random.Random(2))
    q.jump_to(3)
    assert q.index == 3


def test_a_song_left_near_its_end_finished_and_one_left_early_was_stopped():
    assert finished(195, 200)
    assert not finished(60, 200)
    assert finished(3, 0), "an unknown length cannot tell a stop from an end"


def test_server_rows_become_tracks_and_rows_without_an_id_are_dropped():
    rows = [{"video_id": "a", "title": "T", "artist": "A", "duration_s": 5, "thumbnail_url": "u"},
            {"video_url": "x"}, {"video_id": "b"}]
    t = tracks_from_playlist(rows)
    assert [x.video_id for x in t] == ["a", "b"]
    assert t[1].label == "b", "a song without a title is shown by its id"
    assert tracks_from_playlist({"error": "x"}) == []


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {name}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
