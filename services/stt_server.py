"""
STT server: OpenAI-compatible /v1/audio/transcriptions for Vietnamese, ChunkFormer RNN-T on CPU.
xiaozhi-server (ASR type=openai) calls into this.
Run:  ./run_stt.sh   (port 8001, venv .venv-chunkformer)

2026-12-04: ChunkFormer replaced PhoWhisper-large (MLX). On 9 R1 commands with known answers the
RNN-T model got 8 right (WER 2%) against PhoWhisper's 6 (11%), at 0.14s a clip against 1.25s. Bench
and clips: /Volumes/Data2/dev/asr-bench. It needs its own venv: its deps pin torch/transformers apart
from the other services.
"""
import glob
import math
import os
import re
import shutil
import tempfile
import threading
import time
from datetime import datetime

import numpy as np
import soundfile as sf
import uvicorn
from chunkformer import ChunkFormerModel
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from _logsetup import install_request_logging, make_logger
from speech_rate import too_fast

log = make_logger("stt")

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("STT_PORT", "8001"))
MODEL_PATH = os.environ.get("STT_MODEL_PATH", os.path.join(HERE, "models", "chunkformer-rnnt-large-vie"))

# Clips too short or too quiet to hold a command are dropped before the model runs. Real short
# commands like "tắt" or "bật đèn" must still pass.
MIN_DURATION = float(os.environ.get("STT_MIN_DUR", "0.30"))   # seconds
MIN_RMS = float(os.environ.get("STT_MIN_RMS", "0.006"))       # 0..1 (silence ~0)
# Only the FIRST MAX_DURATION seconds of a clip are transcribed. A clip far longer than a command is
# the device listening on while background speech (the ward loudspeaker, a TV) keeps the VAD open
# (2026-10-31: clips of 33s, 54s, 128s). The command sits at the start, right after the wake word,
# so truncating keeps it where dropping the whole clip lost it. 0 = no cap.
MAX_DURATION = float(os.environ.get("STT_MAX_DUR", "20"))
# Silero VAD drops clips with no speech (noise, TV, silence) before the model runs.
VAD_ENABLED = os.environ.get("STT_VAD", "1") == "1"
VAD_THRESHOLD = float(os.environ.get("STT_VAD_THRESHOLD", "0.5"))

# A transcript holding any of these is a YouTube outro the model invents on silence or noise, not a
# command. Whole outro phrases only: bare "hẹn gặp lại", "phụ đề", "cho kênh", "bấm chuông",
# "subscribe" or "đăng ký kênh" also dropped "tạm biệt, hẹn gặp lại nha", "mở phụ đề lên",
# "bấm chuông cửa" and "đăng ký kênh Sơn Tùng giúp tao".
HALLUCINATION_MARKERS = [
    "ghiền mì gõ", "hãy subscribe", "nhớ subscribe", "subscribe cho kênh", "subscribe để",
    "hãy đăng ký kênh", "hãy đăng kí kênh", "nhớ đăng ký kênh", "nhớ đăng kí kênh",
    "đăng ký kênh để", "đăng kí kênh để",
    "đăng ký cho kênh", "đăng kí cho kênh", "ủng hộ cho kênh", "theo dõi và ủng hộ",
    "lalaschool", "la la school",
    "cảm ơn các bạn đã xem", "cảm ơn các bạn đã theo dõi", "cảm ơn đã xem",
    "cảm ơn các bạn đã lắng nghe", "cảm ơn đã lắng nghe",
    "like và đăng ký", "đừng quên đăng ký", "chuông thông báo",
    "hẹn gặp lại các bạn", "hẹn gặp lại mọi người", "trong những video tiếp theo",
    "trong video tiếp theo", "video hấp dẫn", "bỏ lỡ những video",
    "phụ đề bởi", "phụ đề được thực hiện", "amara org",
    "thank you for watching", "thanks for watching", "for watching",
]

# The last SAVE_KEEP clips from the R1 are kept in asr_debug/, rms and transcript in the name, to look
# back at what was misheard.
SAVE_AUDIO = os.environ.get("STT_SAVE_AUDIO", "1") == "1"
SAVE_DIR = os.path.join(HERE, "asr_debug")
SAVE_KEEP = int(os.environ.get("STT_SAVE_KEEP", "60"))

# After a night idle macOS compresses the model's 885MB down to ~19MB resident, and the first request
# took 0.76s against 0.12s warm (2026-12-05). Decoding a second of silence while idle keeps the
# weights resident. 0 = off.
KEEP_WARM_S = float(os.environ.get("STT_KEEP_WARM_S", "60"))


def _read_mono(path):
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data, sr


def _audio_gate(path):
    """Returns (ok, reason). ok=False -> drop the clip without running the model."""
    try:
        data, sr = _read_mono(path)
    except Exception:
        return True, ""  # unreadable here: let the model decide
    if data.size == 0:
        return False, "rỗng"
    dur = data.size / float(sr or 16000)
    rms = float(np.sqrt(np.mean(np.square(data))))
    if dur < MIN_DURATION:
        return False, f"quá ngắn {dur:.2f}s"
    if rms < MIN_RMS:
        return False, f"quá nhỏ rms={rms:.4f}"
    return True, ""


def _truncate_to_max(path):
    """Cut the clip at `path` down to its first MAX_DURATION seconds, in place.
    Returns the original duration if it was cut, else None. An unreadable file is left alone."""
    if MAX_DURATION <= 0:
        return None
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=False)
        dur = len(data) / float(sr or 16000)
        if dur <= MAX_DURATION:
            return None
        sf.write(path, data[: int(MAX_DURATION * sr)], sr, format="WAV", subtype="PCM_16")
        return dur
    except Exception as e:
        log(f"cắt clip dài lỗi (để nguyên): {e}", level="WARN")
        return None


# A transcript made only of these words, naming a channel or "subscribe", is an invented outro
# ("Subscribe nhé", "Đăng ký kênh"); a command says more ("đăng ký kênh sơn tùng giúp tao").
OUTRO_WORDS = {"subscribe", "đăng", "ký", "kí", "kênh", "đừng", "quên", "like", "share", "và", "nhé", "nha",
               "nhấn", "bấm", "cho", "mình"}


def _looks_like_hallucination(text: str) -> bool:
    # Punctuation is read as a space, so "Cảm ơn các bạn, đã xem" still matches.
    words = "".join(c if c.isalnum() else " " for c in text.lower()).split()
    if not words:
        return True
    t = " ".join(words)
    if any(m in t for m in HALLUCINATION_MARKERS):
        return True
    if set(words) <= OUTRO_WORDS and ("subscribe" in words or "kênh" in words):
        return True
    return len(words) >= 4 and len(set(words)) <= 2


def _save_audio(src_path, text):
    if not SAVE_AUDIO:
        return
    try:
        os.makedirs(SAVE_DIR, exist_ok=True)
        try:
            data, _ = _read_mono(src_path)
            rms = float(np.sqrt(np.mean(np.square(data)))) if data.size else 0.0
        except Exception:
            rms = 0.0
        snippet = re.sub(r"[^0-9A-Za-zÀ-ỹ]+", "_", (text or "EMPTY"))[:40].strip("_") or "EMPTY"
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        shutil.copyfile(src_path, os.path.join(SAVE_DIR, f"{ts}_rms{rms:.4f}_{snippet}.wav"))
        files = sorted(glob.glob(os.path.join(SAVE_DIR, "*.wav")), key=os.path.getmtime)
        for f in files[:-SAVE_KEEP]:
            try:
                os.remove(f)
            except Exception:
                pass
    except Exception as e:
        log(f"lưu audio lỗi: {e}")


_model = ChunkFormerModel.from_pretrained(MODEL_PATH)
log(f"model '{MODEL_PATH}' (CPU)")

# The keep-warm thread and the request handler run the model from different OS threads.
_model_lock = threading.Lock()
# When a real request last ran the model; the keep-warm loop skips a cycle that had one.
_last_activity = time.time()


def _decode(path):
    with _model_lock:
        return _model.endless_decode(audio_path=path, chunk_size=64, left_context_size=128,
                                     right_context_size=128, total_batch_duration=1800,
                                     return_timestamps=False).strip()


def _transcribe(path):
    global _last_activity
    _last_activity = time.time()
    return _decode(path)


# endless_decode reads only from a path.
_SILENCE_WAV = os.path.join(tempfile.gettempdir(), "stt-keep-warm.wav")
sf.write(_SILENCE_WAV, np.zeros(16000, dtype=np.float32), 16000)

_t = time.time()
_decode(_SILENCE_WAV)
log(f"warmup xong ({time.time()-_t:.2f}s)")


def _keep_warm_loop():
    while True:
        cycle_start = time.time()
        time.sleep(KEEP_WARM_S)
        if _last_activity >= cycle_start:
            continue
        try:
            _decode(_SILENCE_WAV)
        except Exception as e:
            log(f"keep-warm lỗi: {e}", level="WARN")


if KEEP_WARM_S > 0:
    threading.Thread(target=_keep_warm_loop, daemon=True).start()
    log(f"keep-warm mỗi {KEEP_WARM_S:.0f}s")


_vad_model = None
if VAD_ENABLED:
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad
        _vad_model = load_silero_vad()
        log("Silero VAD sẵn sàng")
    except Exception as e:
        log(f"VAD load lỗi (tắt VAD): {e}")


def _voiced_seconds(path) -> float:
    """Seconds of speech Silero VAD finds in the clip: 0 for noise/silence, math.inf when it cannot
    tell (VAD off or unloaded, unreadable clip, not 16 kHz), which lets the clip through."""
    if _vad_model is None:
        return math.inf
    try:
        a, sr = _read_mono(path)
        if sr != 16000 or a.size == 0:
            return math.inf
        ts = get_speech_timestamps(a, _vad_model, sampling_rate=16000, threshold=VAD_THRESHOLD)
        return sum(t["end"] - t["start"] for t in ts) / 16000.0
    except Exception as e:
        log(f"VAD lỗi (cho qua): {e}")
        return math.inf


app = FastAPI()
install_request_logging(app, "stt", log)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH, "device": "cpu"}


@app.get("/config")
def get_config():
    """Gate knobs, changed live from the log web UI (:8009) through POST /config."""
    return {
        "vad_enabled": VAD_ENABLED,
        "vad_threshold": VAD_THRESHOLD,
        "min_dur": MIN_DURATION,
        "max_dur": MAX_DURATION,
    }


@app.post("/config")
def set_config(key: str, value: str):
    """Change one knob at runtime, no restart needed."""
    global VAD_ENABLED, VAD_THRESHOLD, MIN_DURATION, MAX_DURATION
    try:
        if key == "max_dur":
            MAX_DURATION = float(value)
        elif key == "vad_enabled":
            VAD_ENABLED = value in ("1", "true", "True", "on")
        elif key == "vad_threshold":
            VAD_THRESHOLD = float(value)
        elif key == "min_dur":
            MIN_DURATION = float(value)
        else:
            return {"ok": False, "error": f"key lạ: {key}"}
        log(f"config đổi: {key} = {value}")
    except Exception as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True}


@app.post("/v1/audio/transcriptions")
async def transcribe(file: UploadFile = File(...), model: str = Form(None)):
    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        path = tmp.name
    try:
        cut_from = _truncate_to_max(path)
        if cut_from:
            log(f"clip dài {cut_from:.1f}s -> chỉ dịch {MAX_DURATION:.0f}s đầu")
        ok, reason = _audio_gate(path)
        if not ok:
            log(f"bỏ qua audio {reason}")
            _save_audio(path, f"GATED_{reason}")
            return JSONResponse({"text": ""})
        voiced = _voiced_seconds(path) if VAD_ENABLED else math.inf
        if voiced == 0:
            log("bỏ: VAD không thấy giọng (ồn/im)")
            _save_audio(path, "VAD_no_speech")
            return JSONResponse({"text": ""})
        t0 = time.perf_counter()
        text = _transcribe(path)
        dt = time.perf_counter() - t0
        _save_audio(path, text)
    finally:
        os.unlink(path)
    if _looks_like_hallucination(text):
        log(f"bỏ qua câu nghi ảo giác ({dt:.1f}s): {text!r}")
        text = ""
    elif too_fast(text, voiced):
        log(f"bỏ qua câu dài hơn giọng ({voiced:.2f}s có giọng, {dt:.1f}s): {text!r}")
        text = ""
    elif text:
        log(f"STT OK ({dt:.1f}s): {text!r}")
    else:
        log(f"STT rỗng ({dt:.1f}s)")
    return JSONResponse({"text": text})


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT, access_log=False)
