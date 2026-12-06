"""stt_server's HTTP side, with the ChunkFormer model replaced by a scripted one.

The server loads the model at import, so a fake `chunkformer` module stands in for it before the
import. Covered: the gates in front of the model (too short, too quiet, no voice, too long), the
outro and speech-rate filters behind it, and the live config endpoints.
"""
import importlib
import io
import os
import sys
import types

import numpy as np
import pytest
import soundfile as sf

SERVICES = os.path.join(os.path.dirname(__file__), "..")


class FakeModel:
    text = "bật đèn phòng khách"
    decoded = []  # (path, seconds) per decode

    @classmethod
    def from_pretrained(cls, path):
        return cls()

    def endless_decode(self, audio_path, **kw):
        data, sr = sf.read(audio_path)
        FakeModel.decoded.append((audio_path, len(data) / sr))
        return FakeModel.text


@pytest.fixture(scope="module")
def stt():
    os.environ.update({"STT_KEEP_WARM_S": "0", "STT_SAVE_AUDIO": "0", "STT_VAD": "0"})
    sys.modules["chunkformer"] = types.SimpleNamespace(ChunkFormerModel=FakeModel)
    sys.path.insert(0, SERVICES)
    module = importlib.import_module("stt_server")
    yield module
    sys.modules.pop("stt_server", None)


@pytest.fixture
def client(stt):
    from fastapi.testclient import TestClient
    FakeModel.text = "bật đèn phòng khách"
    FakeModel.decoded.clear()
    stt.VAD_ENABLED, stt.MAX_DURATION, stt.MIN_DURATION = False, 20.0, 0.30
    return TestClient(stt.app)


def wav(seconds, amplitude=0.2, rate=16000):
    t = np.arange(int(seconds * rate)) / rate
    buf = io.BytesIO()
    sf.write(buf, (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32), rate, format="WAV")
    return buf.getvalue()


def post(client, audio):
    r = client.post("/v1/audio/transcriptions", files={"file": ("clip.wav", audio, "audio/wav")})
    assert r.status_code == 200, r.text
    return r.json()["text"]


def test_speech_is_transcribed(client):
    assert post(client, wav(1.5)) == "bật đèn phòng khách"
    assert len(FakeModel.decoded) == 1


@pytest.mark.parametrize("audio,why", [(wav(0.1), "too short"), (wav(1.5, amplitude=0.001), "too quiet")])
def test_gated_clips_never_reach_the_model(client, audio, why):
    assert post(client, audio) == "", why
    assert FakeModel.decoded == [], f"{why}: the model still ran"


def test_a_long_clip_is_cut_to_the_cap(client, stt):
    assert post(client, wav(25)) == "bật đèn phòng khách"
    assert FakeModel.decoded[0][1] == pytest.approx(stt.MAX_DURATION, abs=0.01)


def test_no_voice_by_vad_is_dropped(client, stt, monkeypatch):
    stt.VAD_ENABLED = True
    monkeypatch.setattr(stt, "_voiced_seconds", lambda path: 0)
    assert post(client, wav(1.5)) == ""
    assert FakeModel.decoded == []


def test_an_invented_outro_is_dropped(client):
    FakeModel.text = "Hãy subscribe cho kênh Ghiền Mì Gõ để không bỏ lỡ những video hấp dẫn"
    assert post(client, wav(1.5)) == ""


def test_more_words_than_the_voice_could_hold_are_dropped(client, stt, monkeypatch):
    stt.VAD_ENABLED = True
    monkeypatch.setattr(stt, "_voiced_seconds", lambda path: 0.3)
    FakeModel.text = "hôm nay trời đẹp quá mình đi chơi công viên rồi ăn kem rồi về nhà ngủ một giấc thật dài"
    assert post(client, wav(1.5)) == ""


def test_health_and_config(client, stt):
    assert client.get("/health").json()["status"] == "ok"
    assert client.post("/config", params={"key": "max_dur", "value": "12"}).json() == {"ok": True}
    assert client.post("/config", params={"key": "vad_enabled", "value": "on"}).json() == {"ok": True}
    cfg = client.get("/config").json()
    assert cfg["max_dur"] == 12.0 and cfg["vad_enabled"] is True
    assert client.post("/config", params={"key": "nope", "value": "1"}).json()["ok"] is False
    assert client.post("/config", params={"key": "min_dur", "value": "abc"}).json()["ok"] is False


@pytest.mark.parametrize("text", ["Subscribe", "Đăng ký kênh", "Đừng quên subscribe", "Subscribe nhé",
                                  "Like share và subscribe"])
def test_a_bare_outro_is_dropped(client, text):
    FakeModel.text = text
    assert post(client, wav(1.5)) == ""


@pytest.mark.parametrize("text", ["đăng ký kênh sơn tùng giúp tao", "subscribe kênh này đi"])
def test_a_command_about_a_channel_is_kept(client, text):
    FakeModel.text = text
    assert post(client, wav(1.5)) == text
