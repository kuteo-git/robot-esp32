"""A segment is heard as VieNeu makes it (core/providers/tts/base.py, core/utils/util.py).

The R1 waited for each segment's whole WAV before its first frame: 0.5 s for a short line, 1.4 s
for 113 characters. Asked for OpenAI's stream_format "audio", VieNeu sends its first audio in a
tenth of a second; these hold that the samples are the ones a whole file gave, and that a failure
is retried only while nothing has gone out to the speaker.

Run: services/.venv-xiaozhi/bin/python tests/test_tts_streamed.py
"""
import io, math, os, struct, sys, threading, wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pydub import AudioSegment

from core.providers.tts.base import TTSProviderBase
from core.providers.tts.custom import TTSProvider
from core.providers.tts.dto.dto import SentenceType
from core.utils.util import wav_stream_to_pcm


def _wav(rate=48000, seconds=1.3):
    pcm = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / rate) * math.sin(i / 900)))
                   for i in range(int(rate * seconds)))
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm)
    return out.getvalue()


def _cut(data, size):
    return [data[i:i + size] for i in range(0, len(data), size)]


def test_a_streamed_wav_is_the_samples_a_whole_file_gives():
    wav = _wav()
    whole = AudioSegment.from_file(io.BytesIO(wav), format="wav").set_frame_rate(24000).raw_data
    for size in (1, 7, 45, 4800, 100000):
        assert b"".join(wav_stream_to_pcm(_cut(wav, size), 24000, 1)) == whole, size


def test_a_stream_names_no_length():
    wav = bytearray(_wav())
    wav[4:8] = wav[40:44] = b"\xff\xff\xff\xff"
    whole = AudioSegment.from_file(io.BytesIO(_wav()), format="wav").set_frame_rate(16000).raw_data
    assert b"".join(wav_stream_to_pcm(_cut(bytes(wav), 4800), 16000, 1)) == whole


def test_a_stereo_connection_hears_the_voice_at_its_own_speed():
    """The R1 asks for two channels: one channel's samples read as pairs played twice as fast, an
    octave up."""
    wav = _wav()
    whole = AudioSegment.from_file(io.BytesIO(wav), format="wav").set_channels(2).set_frame_rate(24000).raw_data
    for size in (1, 7, 4800):
        assert b"".join(wav_stream_to_pcm(_cut(wav, size), 24000, 2)) == whole, size


def test_the_provider_speaks_in_the_channels_the_device_asked_for():
    class Voice(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(_wav())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Voice)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/"
        for channels in (1, 2):
            tts = TTSProvider({"url": url, "method": "POST", "stream": True, "params": {"input": "{prompt_text}"}}, True)
            tts.conn = SimpleNamespace(sample_rate=48000, channels=channels)
            heard = b"".join(tts.speech_pcm("Chào mày."))
            assert len(heard) / (48000 * 2 * channels) == 1.3, channels
    finally:
        server.shutdown()


class _Conn:
    def __init__(self):
        self.stop_event = threading.Event()
        self.client_abort = False
        self.audio_format = "opus"


class _Encoder:
    def __init__(self, frames):
        self.frames = frames

    def encode_pcm_to_opus_stream(self, pcm, end_of_stream, callback):
        callback(("end",) if end_of_stream else ("pcm", pcm))


class _TTS(TTSProviderBase):
    def __init__(self, attempts):
        super().__init__({}, delete_audio_file=True)
        self.attempts = attempts
        self.asked = 0
        self.conn = _Conn()
        self.opus_encoder = _Encoder(None)
        self.current_sentence_id = "s1"

    async def text_to_speak(self, text, output_file):
        raise AssertionError("a streamed segment never waits for a whole file")

    def speech_pcm(self, text):
        attempt = self.attempts[self.asked]
        self.asked += 1
        for part in attempt:
            if part == "fail":
                raise OSError("connection reset")
            yield part


def _speak(attempts):
    tts = _TTS(attempts)
    tts.streams_speech = True
    sent = []
    tts.to_tts_stream("Dạ, có ba bài mới.", opus_handler=sent.append)
    queued = []
    while not tts.tts_audio_queue.empty():
        queued.append(tts.tts_audio_queue.get()[0])
    return tts, sent, queued


def test_the_first_frame_goes_out_as_soon_as_the_first_samples_arrive():
    tts, sent, queued = _speak([[b"\x01\x00", b"\x02\x00"]])
    assert queued == [SentenceType.FIRST]
    assert sent == [("pcm", b"\x01\x00"), ("pcm", b"\x02\x00"), ("end",)]


def test_a_failure_before_any_sound_is_tried_again():
    tts, sent, queued = _speak([["fail"], [b"\x01\x00"]])
    assert tts.asked == 2 and queued == [SentenceType.FIRST]
    assert sent == [("pcm", b"\x01\x00"), ("end",)]


def test_a_segment_cut_off_halfway_is_not_said_again():
    tts, sent, queued = _speak([[b"\x01\x00", "fail"], [b"\x09\x00"]])
    assert tts.asked == 1 and queued == [SentenceType.FIRST]
    assert sent == [("pcm", b"\x01\x00")]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
