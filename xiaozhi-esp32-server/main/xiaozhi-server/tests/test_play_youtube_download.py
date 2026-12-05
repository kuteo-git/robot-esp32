"""A YouTube song reaches the robot over pytube's HTTP API only.

pytube downloads the song (/v3/video) and serves the mp3 (/v3/mp3); this server copies it into
its own cache. Nothing here may depend on where pytube keeps its files, so pytube can move.

Run: services/.venv-xiaozhi/bin/python tests/test_play_youtube_download.py
"""

import os, sys, time, shutil, tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from plugins_func.functions import play_youtube

MP3 = b"ID3" + b"\x00" * 4096


class _Response:
    def __init__(self, status, body=b"", payload=None):
        self.status_code, self._body, self._payload = status, body, payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def json(self):
        return self._payload

    def iter_content(self, chunk_size=1):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i:i + chunk_size]


class FakePytube:
    """pytube's /v3/video and /v3/mp3, answering from `songs` (video id -> mp3 bytes)."""

    def __init__(self, songs, refused=False):
        self.songs, self.refused, self.calls = songs, refused, []

    def __call__(self, url, params=None, **kw):
        self.calls.append(url)
        vid = url.rsplit("/", 1)[1]
        if "/v3/video/" in url:
            if self.refused:
                return _Response(503, payload={"bot_check": True})
            return _Response(200, payload={"mp3_url": f"/v3/mp3/{vid}"})
        if "/v3/mp3/" in url:
            if vid in self.songs:
                return _Response(200, self.songs[vid])
            return _Response(404, payload={"error": "MP3 not found"})
        raise AssertionError(f"unexpected request {url}")


def _with(fake, body):
    saved = play_youtube.requests.get
    play_youtube.requests.get = fake
    cache = tempfile.mkdtemp()
    try:
        body(cache)
    finally:
        play_youtube.requests.get = saved
        shutil.rmtree(cache)


def test_the_mp3_pytube_serves_is_copied_into_this_servers_cache():
    fake = FakePytube({"abcdefghijk": MP3})

    def body(cache):
        path = play_youtube._download("abcdefghijk", cache)
        assert path == os.path.join(cache, "youtube", "abcdefghijk.mp3"), path
        with open(path, "rb") as f:
            assert f.read() == MP3
        assert [u.split("114")[-1] for u in fake.calls] == ["/v3/video/abcdefghijk", "/v3/mp3/abcdefghijk"]

    _with(fake, body)


def test_a_song_already_copied_is_not_asked_for_again():
    fake = FakePytube({"abcdefghijk": MP3})

    def body(cache):
        first = play_youtube._download("abcdefghijk", cache)
        fake.calls.clear()
        assert play_youtube._download("abcdefghijk", cache) == first
        assert fake.calls == []

    _with(fake, body)


def test_a_song_pytube_could_not_serve_is_none_and_leaves_no_file():
    fake = FakePytube({})

    def body(cache):
        assert play_youtube._download("missingsong", cache) is None
        folder = os.path.join(cache, "youtube")
        assert not os.path.isdir(folder) or os.listdir(folder) == []

    _with(fake, body)


def test_youtubes_bot_check_stops_the_queue():
    fake = FakePytube({"abcdefghijk": MP3}, refused=True)

    def body(cache):
        try:
            play_youtube._download("abcdefghijk", cache)
        except play_youtube.YouTubeRefused:
            return
        raise AssertionError("a bot check must raise YouTubeRefused")

    _with(fake, body)


def test_only_the_newest_songs_are_kept():
    ids = [f"song{i:07d}" for i in range(5)]
    fake = FakePytube({vid: MP3 for vid in ids})

    def body(cache):
        folder = os.path.join(cache, "youtube")
        for n, vid in enumerate(ids):
            play_youtube._download(vid, cache)
            os.utime(os.path.join(folder, f"{vid}.mp3"), (time.time() + n, time.time() + n))
        play_youtube._keep_newest(folder, keep=3)
        assert sorted(os.listdir(folder)) == [f"{vid}.mp3" for vid in ids[-3:]]

    _with(fake, body)


class _Conn:
    def __init__(self, plugins):
        self.config = {"plugins": plugins}


def test_the_default_cache_is_outside_the_folder_the_tts_layer_empties():
    cache = os.path.normpath(play_youtube._music_cache_dir(_Conn({})))
    assert not cache.startswith("tmp"), cache


def test_the_cache_folder_can_be_configured():
    assert play_youtube._music_cache_dir(_Conn({"play_youtube": {"cache_dir": "/x/music"}})) == "/x/music"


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
    if failed:
        sys.exit(1)
    print("ALL play_youtube download TESTS PASSED")
