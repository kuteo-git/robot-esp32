"""Time the local speech services, idle and with the Mac busy.

VieNeu reads a sentence, and that audio is sent to the STT server, so no recorded speech is needed.
--hogs N starts N busy processes from this shell for the run, the way a heavy job started from a
terminal competes with the services.

    python services/bench_voice_path.py --runs 5
    python services/bench_voice_path.py --runs 5 --hogs 10
"""
import argparse
import json
import statistics
import subprocess
import sys
import time
import urllib.request
import uuid

HOG = "import numpy as n\na = n.random.rand(800, 800)\nwhile True: a @ a"
SENTENCES = ["Dạ, hôm nay trời nắng nhẹ, khoảng hai mươi tám độ.", "Bây giờ là sáu giờ mười lăm phút sáng.",
             "Dạ, một cộng một bằng hai.", "Ngày mai có thể có mưa rào vào buổi chiều."]


def speak(tts, text):
    req = urllib.request.Request(f"{tts}/v1/audio/speech", json.dumps(
        {"model": "tts-1", "input": text, "response_format": "wav"}).encode(), {"Content-Type": "application/json"})
    t = time.perf_counter()
    wav = urllib.request.urlopen(req, timeout=180).read()
    return time.perf_counter() - t, wav


def transcribe(stt, wav):
    b = uuid.uuid4().hex
    body = (f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="q.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n").encode() + wav + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(f"{stt}/v1/audio/transcriptions", body,
                                 {"Content-Type": f"multipart/form-data; boundary={b}"})
    t = time.perf_counter()
    text = json.loads(urllib.request.urlopen(req, timeout=180).read()).get("text", "")
    return time.perf_counter() - t, text


def summary(name, xs):
    return f"{name} median {statistics.median(xs):.2f}s range {min(xs):.2f}-{max(xs):.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--hogs", type=int, default=0)
    ap.add_argument("--tts", default="http://127.0.0.1:8002")
    ap.add_argument("--stt", default="http://127.0.0.1:8001")
    a = ap.parse_args()
    hogs = [subprocess.Popen([sys.executable, "-c", HOG]) for _ in range(a.hogs)]
    tts_s, stt_s, empty = [], [], 0
    try:
        time.sleep(2 if hogs else 0)
        for i in range(a.runs):
            dt_tts, wav = speak(a.tts, SENTENCES[i % len(SENTENCES)])
            dt_stt, text = transcribe(a.stt, wav)
            tts_s.append(dt_tts)
            stt_s.append(dt_stt)
            empty += not text
            print(f"run {i}: tts {dt_tts:.2f}s ({len(wav)} bytes), stt {dt_stt:.2f}s, "
                  f"text {'heard' if text else 'EMPTY'}", flush=True)
    finally:
        for h in hogs:
            h.kill()
    print(f"hogs={a.hogs} runs={a.runs}: {summary('tts', tts_s)}; {summary('stt', stt_s)}; empty {empty}")
    return 1 if empty else 0


if __name__ == "__main__":
    sys.exit(main())
