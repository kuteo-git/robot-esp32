"""The question asked after a typed command is heard from its first word.

A typed command ("hi" from the R1's button, "alo") used to set just_woken_up, which drops all
audio for 2s from the first packet that arrives. On the R1 the first packet arrives as the user
starts the question after the greeting, so the start of every first question was lost
(asr_debug 2026-12-04 10:28:19, 11:02:38, 11:03:48: only "...thế nào" reached Whisper). The flag
exists to keep a spoken wake word's tail out of ASR; a typed command has no tail.

Run: services/.venv-xiaozhi/bin/python -m pytest tests/test_typed_command_hears_next_question.py
"""

import asyncio
import collections
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.handle import receiveAudioHandle
from core.handle.textHandler import listenMessageHandler
from core.handle.textHandler.listenMessageHandler import ListenTextMessageHandler


class _Logger:
    def bind(self, **kw):
        return self

    def __getattr__(self, name):
        return lambda *a, **kw: None


class _Vad:
    def is_vad(self, conn, audio):
        return True


class _Asr:
    def __init__(self):
        self.received = []

    async def receive_audio(self, conn, audio, have_voice):
        self.received.append(audio)


class _Conn:
    def __init__(self):
        self.logger = _Logger()
        self.config = {"wakeup_words": ["Alexa"], "enable_greeting": False}
        self.client_is_speaking = False
        self.client_listen_mode = "auto"
        self.client_audio_buffer = bytearray()
        self.client_voice_window = collections.deque(maxlen=5)
        self.asr_audio = []
        self.last_activity_time = 0.0
        self.close_after_chat = False
        self.vad = _Vad()
        self.asr = _Asr()

    def reset_audio_states(self):
        self.client_voice_window.clear()
        self.asr_audio = []


def _typed(text):
    return {"type": "listen", "state": "detect", "mode": "manual", "text": text}


def test_audio_right_after_a_typed_command_reaches_asr(monkeypatch):
    async def no_chat(conn, text):
        return None

    monkeypatch.setattr(listenMessageHandler, "startToChat", no_chat)
    monkeypatch.setattr(listenMessageHandler, "enqueue_asr_report", lambda *a, **kw: None)
    conn = _Conn()

    async def scenario():
        await ListenTextMessageHandler().handle(conn, _typed("hi"))
        conn.client_listen_mode = "auto"
        await receiveAudioHandle.handleAudioMessage(conn, b"first-packet-of-the-question")

    asyncio.run(scenario())
    assert conn.asr.received == [b"first-packet-of-the-question"]
