"""Tests for the streaming music player (core/utils/music_player.py).

A cast used to wait for a whole-file download and an mp3 conversion before its first sound: 42 s
for a two-hour song (2026-12-07). The player reads the source as it plays, so these tests pin what
the household hears: every frame once and in order, at the pace it plays, from the second asked
for; a stop that stops; a broken read picked up where it broke, at most three times.

Run: services/.venv-xiaozhi/bin/python tests/test_music_player.py
"""

import io
import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.utils.music_player import FRAME_S, MusicPlayer, Outcome, Track

RATE = 8000
FRAME_BYTES = int(RATE * FRAME_S) * 2


def tone(seconds):
    """A real audio file `seconds` long, made by ffmpeg."""
    path = os.path.join(tempfile.mkdtemp(), "tone.wav")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
                    "-ar", str(RATE), "-ac", "1", path], check=True)
    return path


class FakeProcess:
    def __init__(self, frames, code=0):
        self.stdout = io.BytesIO(b"\x01\x00" * (FRAME_BYTES // 2) * frames)
        self.stderr = io.BytesIO(b"boom" if code else b"")
        self._code = code
        self.killed = False

    def poll(self):
        return self._code if self.stdout.tell() == len(self.stdout.getvalue()) else None

    def wait(self, timeout=None):
        return self._code

    def kill(self):
        self.killed = True


class Opener:
    """Opens fake sources from a script: each open takes the next (frames, exit code)."""

    def __init__(self, *script):
        self.script = list(script)
        self.opened_at = []

    def __call__(self, source, start_s, rate):
        self.opened_at.append(round(start_s, 2))
        frames, code = self.script.pop(0) if self.script else (0, 1)
        return FakeProcess(frames, code)


def player(sink, **kw):
    kw.setdefault("lead_s", 0.2)
    return MusicPlayer(sink.append, lambda pcm: pcm, RATE, **kw)


def wait_done(run, limit=10):
    assert run.done.wait(limit), "the track never finished"
    return run.outcome


def test_a_file_plays_every_frame_at_the_pace_it_plays():
    path, sent = tone(1.2), []
    p = player(sent)
    began = time.monotonic()
    outcome = wait_done(p.play(Track("tone", path)))
    took = time.monotonic() - began
    assert outcome is Outcome.ENDED, outcome
    assert len(sent) == 20, f"1.2 s is 20 frames of 60 ms, sent {len(sent)}"
    assert all(len(f) == FRAME_BYTES for f in sent)
    assert 0.85 <= took <= 1.5, f"paced in real time less the lead, took {took:.2f}s"


def test_a_seek_starts_at_that_second():
    path, sent = tone(1.2), []
    outcome = wait_done(player(sent).play(Track("tone", path, start_s=0.6)))
    assert outcome is Outcome.ENDED
    assert len(sent) == 10, f"the last 0.6 s is 10 frames, sent {len(sent)}"


def test_stop_stops_the_sound_and_says_where_it_was():
    path, sent = tone(3), []
    p = player(sent)
    run = p.play(Track("tone", path))
    time.sleep(0.6)
    at = p.stop()
    count = len(sent)
    time.sleep(0.3)
    assert run.outcome is Outcome.STOPPED, run.outcome
    assert len(sent) == count, "frames kept coming after stop"
    assert 0.45 <= at <= 0.75, f"stopped 0.6 s in, said {at:.2f}"


def test_the_position_is_what_has_played():
    path, sent = tone(3), []
    p = player(sent, lead_s=0.5)
    p.play(Track("tone", path, start_s=1.0))
    time.sleep(0.5)
    at = p.position_s
    p.stop()
    assert 1.35 <= at <= 1.65, f"half a second after starting at 1 s, said {at:.2f}"
    assert len(sent) * FRAME_S > 0.5 + 0.3, "the lead is sent ahead of the position"


def test_a_broken_read_is_picked_up_where_it_broke():
    sent, opener = [], Opener((5, 1), (10, 0))
    outcome = wait_done(player(sent, opener=opener, lead_s=5).play(Track("song", "http://x", start_s=2.0)))
    assert outcome is Outcome.ENDED, outcome
    assert opener.opened_at == [2.0, 2.3], f"reopened at 2 s + five frames, got {opener.opened_at}"
    assert len(sent) == 15


def test_three_retries_then_it_fails():
    sent, opener = [], Opener((1, 1), (1, 1), (1, 1), (1, 1), (50, 0))
    outcome = wait_done(player(sent, opener=opener, lead_s=5).play(Track("song", "http://x")))
    assert outcome is Outcome.FAILED, outcome
    assert len(opener.opened_at) == 4, f"one try and three retries, opened {len(opener.opened_at)} times"


def test_a_read_that_ends_short_of_the_known_length_is_a_break():
    sent, opener = [], Opener((10, 0), (100, 0))
    run = player(sent, opener=opener, lead_s=20).play(Track("song", "http://x", duration_s=6.6))
    assert wait_done(run) is Outcome.ENDED
    assert opener.opened_at == [0.0, 0.6], f"0.6 s of a 6.6 s song is not its end, got {opener.opened_at}"


def test_a_preloaded_track_is_not_opened_twice():
    sent, opener = [], Opener((3, 0))
    p = player(sent, opener=opener, lead_s=5)
    track = Track("next", "http://next")
    p.preload(track)
    assert wait_done(p.play(track)) is Outcome.ENDED
    assert len(opener.opened_at) == 1 and len(sent) == 3


def test_a_preload_for_another_track_is_dropped():
    sent, opener = [], Opener((3, 0), (4, 0))
    p = player(sent, opener=opener, lead_s=5)
    p.preload(Track("a", "http://a"))
    assert wait_done(p.play(Track("b", "http://b"))) is Outcome.ENDED
    assert len(sent) == 4, "b played, not a's frames"


def test_a_source_that_complains_a_lot_is_still_read_to_its_end():
    """A damaged mp3 makes ffmpeg write ~800 KB of complaints over ten minutes; a pipe nobody reads
    holds 64 KB, then ffmpeg stops and the song with it, without a word."""
    import random
    import threading
    from core.utils.music_player import ffmpeg_pcm

    seconds = 120
    path = os.path.join(tempfile.mkdtemp(), "damaged.mp3")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
                    "-b:a", "32k", path], check=True)
    data = bytearray(open(path, "rb").read())
    rng = random.Random(1)
    for i in range(4000, len(data), 300):
        data[i:i + 40] = bytes(rng.randrange(256) for _ in range(40))
    open(path, "wb").write(data)

    process = ffmpeg_pcm(path, 0, RATE)
    got = []
    reader = threading.Thread(target=lambda: got.append(len(process.stdout.read())), daemon=True)
    reader.start()
    reader.join(30)
    stuck = reader.is_alive()
    process.kill()
    assert not stuck, "ffmpeg stopped writing the song once its complaints filled a pipe"
    whole = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "s16le", "-ac", "1",
                            "-ar", str(RATE), "-"], capture_output=True).stdout
    assert got[0] == len(whole), f"read {got[0]} bytes of the {len(whole)} ffmpeg decodes"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print("ALL music_player TESTS PASSED")
