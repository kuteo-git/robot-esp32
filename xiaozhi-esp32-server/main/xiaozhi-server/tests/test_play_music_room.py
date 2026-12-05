"""play_music_room: a name becomes a YouTube playlist (pytube's /v3/playlist_url), played on the
room's speaker by HA's script.play_music_playlist.

Run: services/.venv-xiaozhi/bin/python tests/test_play_music_room.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from plugins_func.functions import play_music_room

URL = "https://music.youtube.com/playlist?list=PLsontung1234"


class _Response:
    def __init__(self, payload=None):
        self._payload = payload or {}

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def _played(room):
    calls = []
    saved = play_music_room.requests.get, play_music_room.requests.post, play_music_room.initialize_hass_handler
    play_music_room.requests.get = lambda url, params=None, **kw: calls.append(("GET", url, params)) or _Response({"url": URL})
    play_music_room.requests.post = lambda url, headers=None, json=None, **kw: calls.append(("POST", url, json)) or _Response()
    play_music_room.initialize_hass_handler = lambda conn: {"base_url": "http://ha", "api_key": "k"}
    try:
        play_music_room._do_play(object(), "Sơn Tùng", room)
    finally:
        play_music_room.requests.get, play_music_room.requests.post, play_music_room.initialize_hass_handler = saved
    return calls


def test_a_name_plays_its_playlist_on_the_rooms_speaker():
    calls = _played("me")
    assert calls[0] == ("GET", play_music_room.PYTUBE_BASE + "/v3/playlist_url", {"q": "Sơn Tùng"})
    assert calls[1] == ("POST", "http://ha/api/services/script/play_music_playlist",
                        {"player": "media_player.googlehome9050", "playlist": URL, "shuffle": False})
    assert len(calls) == 2


def test_every_room_has_a_speaker():
    for room in play_music_room.ROOM_MAP:
        assert _played(room)[1][2]["player"].startswith("media_player.")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {e!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
