import os
import json
import uuid
import requests
from config.logger import setup_logging
from datetime import datetime
from core.providers.tts.base import TTSProviderBase
from core.utils.util import wav_stream_to_pcm

TAG = __name__
logger = setup_logging()

class TTSProvider(TTSProviderBase):
    def __init__(self, config, delete_audio_file):
        super().__init__(config, delete_audio_file)
        self.url = config.get("url")
        self.method = config.get("method", "GET")
        self.headers = config.get("headers", {})
        self.audio_file_type = config.get("format", "wav")
        self.output_file = config.get("output_dir", "tmp/")
        self.params = config.get("params")

        if isinstance(self.params, str):
            try:
                self.params = json.loads(self.params)
            except json.JSONDecodeError:
                raise ValueError("Custom TTS配置参数出错,无法将字符串解析为对象")
        elif not isinstance(self.params, dict):
            raise TypeError("Custom TTS配置参数出错, 请参考配置说明")
        # `stream: true` for a server that speaks OpenAI's stream_format "audio" (VieNeu does):
        # each segment is heard as it is made instead of once its WAV is whole.
        self.streams_speech = bool(config.get("stream", False))

    def generate_filename(self):
        return os.path.join(self.output_file, f"tts-{datetime.now().date()}@{uuid.uuid4().hex}.{self.audio_file_type}")

    def speech_pcm(self, text):
        """The segment's samples as the server makes them, at this connection's rate and channels."""
        params = dict(self._request_params(text), stream_format="audio")
        with requests.post(self.url, json=params, headers=self.headers, timeout=self.tts_timeout, stream=True) as resp:
            if resp.status_code != 200:
                raise Exception(f"Custom TTS请求失败: {resp.status_code} - {resp.text}")
            yield from wav_stream_to_pcm(
                resp.iter_content(chunk_size=4800), self.conn.sample_rate, self.conn.channels
            )

    async def text_to_speak(self, text, output_file):
        request_params = self._request_params(text)
        if self.method.upper() == "POST":
            resp = requests.post(self.url, json=request_params, headers=self.headers, timeout=self.tts_timeout)
        else:
            resp = requests.get(self.url, params=request_params, headers=self.headers, timeout=self.tts_timeout)
        if resp.status_code == 200:
            if output_file:
                with open(output_file, "wb") as file:
                    file.write(resp.content)
            else:
                return resp.content
        else:
            error_msg = f"Custom TTS请求失败: {resp.status_code} - {resp.text}"
            logger.bind(tag=TAG).error(error_msg)
            raise Exception(error_msg)  # 抛出异常，让调用方捕获

    def _request_params(self, text):
        request_params = {}
        for k, v in self.params.items():
            if isinstance(v, str) and "{prompt_text}" in v:
                v = v.replace("{prompt_text}", text)
            request_params[k] = v

        # Per-turn voice (see TTSMessageDTO.voice). Without this the request carries only the text
        # and VieNeu falls back to whatever voice is globally selected, so a bulletin could not be
        # read in its own voice while the assistant keeps its normal one.
        voice = getattr(self, "current_voice", None)
        if voice:
            request_params.setdefault("voice", voice)
        return request_params
