"""F2: play_music("random") must play a random track, never a song whose name resembles the keyword.

The translation of the play_music intent turned the Chinese "random play" phrase (which left an
empty song name after the keyword) into "phát nhạc ngẫu nhiên". handle_music_command now reads
"ngẫu nhiên" as a song name and fuzzy-matches it (ratio > 0.4) against the library, so a track
such as "ngẫu hứng.mp3" is played every time instead of a random one.

Expected: play_local_music(conn) with no specific file. Actual today: specific_file="ngẫu hứng.mp3".
Run from the xiaozhi-server dir: python tests/qa_failing/f2_random_music_plays_a_named_song.py
"""
import asyncio, os, sys, tempfile
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from plugins_func.functions import play_music as pm


class _Log:
    def bind(self, **k): return self
    def __getattr__(self, name): return lambda *a, **k: None


class _Conn:
    logger = _Log()
    def __init__(self, music_dir):
        self.config = {"plugins": {"play_music": {"music_dir": music_dir}}}


def main():
    d = tempfile.mkdtemp()
    for name in ("ngẫu hứng.mp3", "zzz.mp3", "qqq.mp3"):
        open(os.path.join(d, name), "wb").close()
    pm.MUSIC_CACHE.clear()
    played = []

    async def fake_play(conn, specific_file=None):
        played.append(specific_file)

    pm.play_local_music = fake_play
    intent = pm.music_command("random")
    asyncio.run(pm.handle_music_command(_Conn(d), intent))
    assert played == [None], f"random play picked a named song: {played}"
    played.clear()
    asyncio.run(pm.handle_music_command(_Conn(d), pm.music_command("ngẫu hứng")))
    assert played and played[0] and played[0].endswith("ngẫu hứng.mp3"), f"a named song was not found: {played}"
    print("ok")


if __name__ == "__main__":
    main()
