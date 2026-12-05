#!/bin/zsh
# STT server (stt_server.py, ChunkFormer RNN-T) on :8001, in its own venv.
cd "$(dirname "$0")"
source .venv-chunkformer/bin/activate
# RMS gate off (rms < 0 is never true): distant voices kept getting dropped (2026-06-26). The VAD and
# the hallucination filter still drop noise.
export STT_MIN_RMS="0"
export STT_SAVE_AUDIO="1"   # keep the last clips in asr_debug/ to look back at what was misheard
export TQDM_DISABLE="1"    # ChunkFormer draws a progress bar per decode; the keep-warm ping would fill the log
export STT_MAX_DUR="20"     # seconds; longer clips are the device listening to a TV until timeout
exec python stt_server.py
