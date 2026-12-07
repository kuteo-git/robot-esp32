"""Plays a song to the device as it is read, instead of after a whole-file download.

A song used to be downloaded whole, converted to mp3 and decoded into memory before its first
frame: 42 s for a two-hour cast (18 s download, 24 s conversion, measured 2026-12-07), against
0.08 s for ffmpeg to hand over the first PCM read straight from the same URL.

ffmpeg reads the source (a URL or a file) from a start second and writes mono PCM at the
connection's rate. Each 60 ms frame is encoded and handed to the sink at the pace it plays,
never more than `lead_s` ahead, so:
- the position is what has really been sent, not a timer that drifts at every pause;
- a stop takes effect within `lead_s`, and memory holds `lead_s` of audio, not the whole song;
- a seek is a new read from that second (HTTP Range), with no download and no trimmed copy.
"""

import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from enum import Enum

FRAME_S = 0.06


@dataclass(frozen=True)
class Track:
    key: str            # what the track is, for logs and to match a preload
    source: str         # anything ffmpeg opens: a URL or a file path
    start_s: float = 0.0
    duration_s: float = 0.0  # 0 when not known: a short read then cannot be told from an end


class Outcome(Enum):
    ENDED = "ended"      # the last frame has been handed over
    STOPPED = "stopped"  # stop() was called
    FAILED = "failed"    # the source broke and every retry broke too


def ffmpeg_pcm(source, start_s, sample_rate):
    """An ffmpeg process writing the source's sound from `start_s` as mono s16le on stdout."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error"]
    if start_s > 0:
        cmd += ["-ss", f"{start_s:.3f}"]
    cmd += ["-i", source, "-vn", "-f", "s16le", "-ac", "1", "-ar", str(sample_rate), "-"]
    # Complaints go to a file: nothing reads them until the song ends, and a damaged source fills a
    # 64 KB pipe in seconds, after which ffmpeg stops writing the song too (800 KB for ten minutes).
    complaints = tempfile.TemporaryFile()
    process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=complaints)
    process.complaints = complaints
    return process


def probe_duration(source):
    """The source's length in seconds from its header (a URL costs one small read), 0 if unknown."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration", "-of", "csv=p=0", source],
            capture_output=True, text=True, timeout=15,
        )
        return float(out.stdout.strip())
    except Exception:
        return 0.0


# A read that ends this far before the known length is a broken source, not the song's end.
_SHORT_READ_S = 3.0


class _Run:
    """One track being played: its thread, how far it got, and how it ended."""

    def __init__(self, track):
        self.track = track
        self.stopping = threading.Event()
        self.done = threading.Event()
        self.outcome = None
        self.released_s = 0.0   # audio handed to the sink, from track.start_s
        self.anchor = None      # monotonic time at which released audio 0 was due
        self.process = None
        self.thread = None

    def position_s(self, now):
        if self.anchor is None:
            return self.track.start_s
        return self.track.start_s + min(self.released_s, max(0.0, now - self.anchor))


class MusicPlayer:
    """Plays one track at a time through `sink(frame)`, paced in real time.

    `encode(pcm)` turns one 60 ms PCM frame into what the sink takes (an Opus packet, or the PCM
    itself). Calls come from the play loop; frames go out from the player's own thread.
    """

    def __init__(self, sink, encode, sample_rate, *, lead_s=1.0, retries=3,
                 opener=ffmpeg_pcm, clock=time.monotonic, log=None):
        self._sink = sink
        self._encode = encode
        self._rate = sample_rate
        self._lead = lead_s
        self._retries = retries
        self._open = opener
        self._clock = clock
        self._log = log
        self._lock = threading.Lock()
        self._run = None
        self._preloaded = None   # (track, process) opened ahead, for a song with no gap before it

    # -- the play loop's side --------------------------------------------------------------

    def play(self, track):
        """Stop whatever plays and start `track`. Returns at once; poll done / outcome."""
        self.stop()
        run = _Run(track)
        run.process = self._take_preloaded(track)
        run.thread = threading.Thread(target=self._play, args=(run,), name=f"music-{track.key}", daemon=True)
        with self._lock:
            self._run = run
        run.thread.start()
        return run

    def preload(self, track):
        """Open `track` now so that play(track) starts with sound already read."""
        with self._lock:
            old, self._preloaded = self._preloaded, None
        if old:
            _kill(old[1])
        try:
            process = self._open(track.source, track.start_s, self._rate)
        except Exception as e:
            self._warn(f"preload {track.key}: {e}")
            return
        with self._lock:
            self._preloaded = (track, process)

    def stop(self):
        """End the current track. Returns where it had got to (seconds into the song)."""
        with self._lock:
            run = self._run
            self._run = None
        if not run:
            return 0.0
        run.stopping.set()
        _kill(run.process)
        if run.thread is not threading.current_thread():
            run.thread.join(timeout=5)
        return run.position_s(self._clock())

    def close(self):
        self.stop()
        with self._lock:
            old, self._preloaded = self._preloaded, None
        if old:
            _kill(old[1])

    @property
    def position_s(self):
        run = self._run
        return run.position_s(self._clock()) if run else 0.0

    def position_of(self, run):
        """Where `run` is or got to, seconds into its song: still answers once it has stopped."""
        return run.position_s(self._clock())

    # -- the player's thread ---------------------------------------------------------------

    def _take_preloaded(self, track):
        with self._lock:
            pre, self._preloaded = self._preloaded, None
        if not pre:
            return None
        if (pre[0].source, pre[0].start_s) == (track.source, track.start_s):
            return pre[1]
        _kill(pre[1])
        return None

    def _play(self, run):
        frame_bytes = int(self._rate * FRAME_S) * 2
        failures = 0
        try:
            while not run.stopping.is_set():
                if run.process is None:
                    run.process = self._open(run.track.source, run.track.start_s + run.released_s, self._rate)
                read_to_end = self._pump(run, frame_bytes)
                if run.stopping.is_set():
                    break
                code = run.process.wait()
                err = _stderr(run.process)
                _kill(run.process)
                run.process = None
                short = (run.track.duration_s > 0 and
                         run.track.start_s + run.released_s < run.track.duration_s - _SHORT_READ_S)
                if read_to_end and code == 0 and not short:
                    run.outcome = Outcome.ENDED
                    return
                failures += 1
                at = run.track.start_s + run.released_s
                self._warn(f"{run.track.key} broke at {at:.0f}s (exit {code}, try {failures}): {err}")
                if failures > self._retries:
                    run.outcome = Outcome.FAILED
                    return
            run.outcome = Outcome.STOPPED
        except Exception as e:
            self._warn(f"{run.track.key}: {e}")
            run.outcome = Outcome.STOPPED if run.stopping.is_set() else Outcome.FAILED
        finally:
            _kill(run.process)
            run.done.set()

    def _pump(self, run, frame_bytes):
        """Hand frames to the sink at the pace they play. True when the source was read to its end."""
        stdout = run.process.stdout
        while not run.stopping.is_set():
            pcm = _read_exactly(stdout, frame_bytes)
            if not pcm:
                return True
            if len(pcm) < frame_bytes:
                pcm += b"\x00" * (frame_bytes - len(pcm))
            now = self._clock()
            if run.anchor is None:
                run.anchor = now
            elif now - run.anchor > run.released_s:
                # The source fell behind (a slow read, a reconnect): play on from here rather than
                # sending a burst to catch up with a clock nobody heard.
                run.anchor = now - run.released_s
            wait = run.anchor + run.released_s - self._lead - now
            if wait > 0 and run.stopping.wait(wait):
                return False
            out = self._encode(pcm)
            if out:
                self._sink(out)
            run.released_s += FRAME_S
        return False

    def _warn(self, text):
        if self._log:
            self._log(text)


def _read_exactly(stream, n):
    buf = b""
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            break
        buf += chunk
    return buf


def _stderr(process):
    """The last of what ffmpeg complained about, for the log."""
    try:
        complaints = getattr(process, "complaints", None)
        if complaints is not None:
            complaints.seek(0)
            text = complaints.read()
        else:
            text = process.stderr.read() if process.stderr else b""
        return (text or b"").decode(errors="replace").strip()[-300:]
    except Exception:
        return ""


def _kill(process):
    if process is None:
        return
    try:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=2)
    except Exception:
        pass
    complaints = getattr(process, "complaints", None)
    if complaints is not None:
        complaints.close()
