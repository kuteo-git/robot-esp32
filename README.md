# Vietnamese voice-assistant robot, self-hosted server

A voice assistant that speaks Vietnamese and runs at home, on a Mac mini M4. It serves a PHICOMM R1
speaker running the [xiaozhi-android](https://github.com/kuteo-git/xiaozhi-android) client, or any
device that speaks the [xiaozhi](https://github.com/78/xiaozhi-esp32) protocol. Speech recognition
and text-to-speech run on the Mac. The language model comes from the client, or from an
OpenAI-compatible endpoint or Ollama that the server is pointed at.

Music, text to speech and the R1's app live in their own repositories; the table under
[Related repositories](#related-repositories) says which you need.

> New here? [`SETUP.md`](SETUP.md) is the full install guide, run from a clean checkout. This README
> is the overview. [`services/README.md`](services/README.md) lists every service with its port,
> environment and settings.

---

## How it works

```
Device (PHICOMM R1 with xiaozhi-android, or another xiaozhi-protocol client)
   │  WebSocket :8000
   ▼
xiaozhi-server (Python, vendored)
   ├─ VAD    SileroVAD (local), cuts each utterance
   ├─ ASR    ChunkFormer RNN-T (local)            → :8001
   ├─ LLM    the client's own model | an OpenAI-compatible endpoint | Ollama
   ├─ TTS    VieNeu-TTS (local, vieneu-server)    → :8002
   └─ Tools  function calls → Home Assistant, weather, news, music, search
   │  HTTP :8003 (OTA + vision)
   ▼
The device reads the server address and timezone from OTA at boot
```

One spoken turn:

1. The device hears its wake word on the device itself, offline, and starts recording.
2. It streams Opus audio over WebSocket to xiaozhi-server on `:8000`.
3. SileroVAD ends the utterance when you stop talking and sends the WAV to the STT server on
   `:8001`, which returns Vietnamese text. A transcript with more words than its voiced seconds
   could hold is dropped as a hallucination (`services/speech_rate.py`).
4. The text, the conversation history and your device list go to the LLM.
5. For a home command the LLM calls a tool (`hass_set_state`, `hass_get_state`,
   `hass_control_area`, `play_music_room` and others), which calls the Home Assistant REST API.
6. The reply goes to VieNeu-TTS on `:8002` ([vieneu-server](https://github.com/kuteo-git/vieneu-server), a separate repository). The server encodes the WAV as Opus (48 kHz stereo,
   160 kbps) and the device plays it.

STT (`:8001`), VieNeu (`:8002`) and xiaozhi-server (`:8000` and `:8003`) are the minimum working
system. Everything else is optional.

---

## Features

- **Local speech.** ChunkFormer RNN-T (`khanhld/chunkformer-rnnt-large-vie`) does the recognition
  on the CPU. VieNeu-TTS speaks in several Vietnamese voices. The default is "Trúc Ly Nam", a
  southern voice trained as a LoRA and served on its own port. No audio leaves the house network.
- **The client brings its model.** The Android client sends its own `llm_config` in `hello`, so the
  server needs no LLM key. A server-side model (any OpenAI-compatible endpoint, or Ollama) is the
  fallback for other clients.
- **Home Assistant control** of lights, fans, AC and music by voice. The assistant remembers the
  last device ("tắt nó đi"), asks which one when a name matches several, and handles "every light
  in the kitchen" in one call.
- **Music on every speaker.** [HA Youtube](https://github.com/kuteo-git/HA-Youtube) (a separate repository) plays YouTube playlists on the R1 and
  the Google Cast speakers as Home Assistant `media_player`s, with a dashboard card. The robot
  reaches its server on `:114` for `play_youtube`, and asks Home Assistant to play a room's music
  (`play_music_room`); "pause", "next" and "shuffle" for a speaker go to its HA Youtube player.
- **Daily news bulletin.** An LLM edits the day's stories into one script, and the speaker starts
  reading about 2 seconds in while the rest is still being written.
- **Helper services** for weather, the lunar calendar, power-outage schedules, web search and a live
  log viewer.

---

## Quick start

[`SETUP.md`](SETUP.md) has the details and prerequisites. The short version:

```bash
git clone https://github.com/kuteo-git/robot-esp32.git && cd robot-esp32

# 1. services/ (the helper services), Python 3.12
python3.12 -m venv services/.venv
services/.venv/bin/pip install -r services/requirements.txt

# 2. STT, in its own venv because ChunkFormer pins its own torch and transformers
python3.14 -m venv services/.venv-chunkformer
services/.venv-chunkformer/bin/pip install -r services/requirements-stt.txt
services/.venv-chunkformer/bin/hf download khanhld/chunkformer-rnnt-large-vie \
    --local-dir services/models/chunkformer-rnnt-large-vie

# 3. xiaozhi-server, Python 3.10 in conda
conda create -n xiaozhi python=3.10 -y
conda run -n xiaozhi pip install -r xiaozhi-esp32-server/main/xiaozhi-server/requirements.txt

# 4. your config from the template (gitignored, never committed)
cp xiaozhi-esp32-server/main/xiaozhi-server/data/.config.example.yaml \
   xiaozhi-esp32-server/main/xiaozhi-server/data/.config.yaml
#    then set your LAN IP and, if you use them, Home Assistant and the device list

# 5. TTS: clone and install kuteo-git/vieneu-server (its README), which serves :8002
# 6. the Silero VAD model (SETUP.md §4.1), then the core loop, one terminal each
services/run_stt.sh                                   # :8001 STT
conda run -n xiaozhi python xiaozhi-esp32-server/main/xiaozhi-server/app.py  # :8000 and :8003
```

Health checks:

```bash
curl http://127.0.0.1:8001/health         # STT
curl http://127.0.0.1:8002/health         # VieNeu
curl http://127.0.0.1:8003/xiaozhi/ota/   # xiaozhi-server OTA
```

Set the device's OTA URL to `http://<your-ip>:8003/xiaozhi/ota/`. The device reads the WebSocket
address from the answer.

On the Mac every service runs as a launchd agent (`~/Library/LaunchAgents/com.user.robot-*.plist`)
with `KeepAlive` set. `start_all.sh` loads them and `stop_all.sh` unloads them. Killing a process by
its port does not stop it, because launchd starts it again within seconds.

The agents an answer passes through (STT, VieNeu, xiaozhi-server, and OmniRoute) are marked
`ProcessType Interactive`, and `start_all.sh` puts the key back if a plist loses it. Without it,
launchd ranks them below any job started from a terminal or an app. On 2026-12-07, with ten busy
processes on the Mac, one sentence of TTS took 41 s instead of 0.6 s, and a spoken question got its
answer after 11 to 17 s or not at all. Marked Interactive, the answer came after 1.1 s under the same
load, as on an idle Mac. `services/bench_voice_path.py --hogs 10` measures it again.

---

## Optional services

Enable only what you want. The services that run in the conda `xiaozhi` env need a few packages
beyond the server's `requirements.txt`:

```bash
conda run -n xiaozhi pip install -r xiaozhi-esp32-server/main/xiaozhi-server/requirements-extra.txt
```

Each `run_*.sh` launcher in `services/` finds its own path and environment, so it works from any
clone location and under launchd.

| Service | Port | Launcher | Notes |
|---|---|---|---|
| weather | 8010 | `run_weather.sh` | Scrapes thoitiet.vn for the `get_weather` tool. Set the page for your area in `WEATHER_URL`. |
| power outage | 8011 | `run_poweroutage.sh` | Power-cut schedule for one Mekong Delta region, for `get_power_outage`. |
| search | 8012 | `run_search.sh` | DuckDuckGo, for `web_search`. |
| lunar calendar | 8013 | `run_lunar.sh` | Today's lunar date, computed locally. `GET /lunar?format=text` returns a sentence ready to speak. |
| news bulletin | 8014 | `run_news.sh` | The `get_news_bulletin` tool. Needs `ffmpeg` and an OpenAI-compatible LLM set in `NEWS_LLM_BASE_URL`, `NEWS_LLM_MODEL` and `NEWS_LLM_API_KEY`. Saying only "đọc bản tin" or "nghe bản tin" runs it with no LLM turn first (`intentHandler.check_direct_news`). |
| VieNeu | 8002 | in vieneu-server | Speech for replies, Home Assistant and film narration, in the "Trúc Ly Nam" voice by default. |
| HA Youtube server | 114 | in HA-Youtube | YouTube audio for `play_youtube` and `play_music_room`. |
| log viewer | 8009 | `run_logweb.sh` | Tails every service's log in the browser. |
| r1-watchdog | none | `run_r1watchdog.sh` | Reboots each R1 listed in `R1_IPS` once a night, over ADB. |

---

## Related repositories

| Repository | What it is | Needed here? |
|---|---|---|
| [vieneu-server](https://github.com/kuteo-git/vieneu-server) | Vietnamese text to speech on `:8002`, the voice of every reply | Yes. [`SETUP.md`](SETUP.md) §4.3 installs it |
| [xiaozhi-android](https://github.com/kuteo-git/xiaozhi-android) | The app for a PHICOMM R1 speaker, the device this server talks to | Only for an R1. Any other xiaozhi-protocol device works without it |
| [HA-Youtube](https://github.com/kuteo-git/HA-Youtube) | YouTube playlists on Home Assistant speakers: a server on `:114`, an integration and a dashboard card | Only for music by voice ("mở nhạc bolero") |

## Home Assistant components

Both live in their own repositories and install from HACS.

- **`r1_player`**, in [xiaozhi-android](https://github.com/kuteo-git/xiaozhi-android/tree/main/custom_components/r1_player),
  is `media_player.r1_direct`: the R1 as a Home Assistant speaker, driving the player in the
  xiaozhi-android app.
- **`pytube_player`**, in [HA Youtube](https://github.com/kuteo-git/HA-Youtube), gives each speaker a `media_player.pytube_*` entity that plays
  YouTube playlists on it, keeps the household's playlists, and serves the dashboard card. Its
  server runs on this machine on `:114`.

---

## Configuration

The active config is `xiaozhi-esp32-server/main/xiaozhi-server/data/.config.yaml`. It overrides the
vendored `config.yaml` and holds your secrets (LLM key, Home Assistant token), so it is gitignored.
Start from `data/.config.example.yaml`.

| Setting | Key | Note |
|---|---|---|
| Timezone | `server.timezone_offset` | `+7` for Vietnam. |
| WebSocket address | `server.websocket` | Change it when the server's IP changes. |
| VAD sensitivity | `VAD.SileroVAD.threshold` | Higher misses quiet speech. Lower lets more noise through. |
| LLM | `selected_module.LLM` | The server's own model, used only when the client sends none. The example selects a placeholder (`KimiLLM`) so the server boots without a key. |
| TTS | `selected_module.TTS` | `VieNeuTTS` (local) or `EdgeTTS` (cloud, faster). |
| Persona | `prompt:` | The assistant's personality, its emotion tags and its home-control rules. |
| Home devices | `plugins.home_assistant.devices` | A block scalar (`devices: \|`) with one `Area,Voice name,entity_id` per line. |
| Audio output format | `xiaozhi.audio_params` | `sample_rate` and `channels` for everything the server sends, 48000 and 2 here. The client must use the same values. The two ends do not negotiate, and a mismatch plays as noise. |

### Audio the server sends

One Opus encoder carries both speech and music, at `xiaozhi.audio_params` and a bitrate set in
`core/utils/opus_encoder_utils.py` (`OPUS_BITRATE` overrides it).

- **Channels matter more than bitrate for music.** Music used to be downmixed to mono before it
  reached Opus, and no bitrate brings a discarded channel back. Speech is mono at the source and
  gains nothing from stereo, since Opus spends almost no bits on a silent side channel.
- **`frame_duration` caps the bitrate.** One Opus packet stops at 1275 bytes. Measured with 60 ms
  stereo frames, 120 kbps gives 899 bytes, 160 gives 1199, 170 gives 1274 and 200 gives 1499. To go
  past about 170 kbps, shorten the frame instead of raising the rate.
- **Measure the wire.** Byte counters on the client (`/proc/net/dev`) show what was sent: 110 kbps
  for mono at 96k, 132 for stereo at 120k, 173 for stereo at 160k. The config only says what the code
  would do.

### The client brings its own model

A client can send `llm_config`, and optionally `ha_config` and `custom_prompt`, in its `hello`. The
server builds an LLM for that session from it, and its own `selected_module.LLM` becomes the
fallback. The [Android client](https://github.com/kuteo-git/xiaozhi-android) does this from its
Settings.

So the server can run with a placeholder LLM in `.config.yaml` and no real key. The client's LLM must
be OpenAI-compatible (`"type": "openai"`), and `selected_module.LLM` must still name a valid section
so the server boots. See [SETUP.md §5.1](SETUP.md#51-byo-model-from-the-client-no-server-side-llm-key).

Restart xiaozhi-server after editing the config.

### Adding a home device

Add a line to `devices:` as `Area,Voice name,entity_id`:

```
Kitchen,fan,switch.kitchen_fan
```

Then restart the server. A new kind of action needs an `elif` branch in `hass_set_state.py`.

---

## Home control and music

- **Lights, switches and AC (scripts):** "turn on the living-room light", "set the AC to 26°".
- **Fans:** speed up and down, a percentage, oscillation, natural or straight airflow on `fan.*`
  entities. `switch.*` fans are on and off only.
- **Whole areas:** "turn off every light in the kitchen" is one `hass_control_area` call.
- **Disambiguation:** "turn on the fan" with several fans makes the assistant ask which room.
- **Context memory:** "turn on the kitchen light", then "turn it off", turns off the kitchen light.
- **Music:** free-form ("play <artist> in the living room"), fixed playlists through Home Assistant
  scripts, and next, shuffle, pause and resume. There is no "previous track" by voice.
- **Music on the robot itself:** `play_youtube` streams the song through ffmpeg instead of waiting
  for the whole file, so the first sound comes about a second after the announcement. "Tua tới phút
  3", "tua tới 30 giây" and "lùi lại 10 giây" seek the song that plays (`play_youtube_seek`). A
  queue that [Mytube](https://github.com/kuteo-git/Mytube) casts to the robot stays in Mytube.
  Edits made there or in R1 Control reach the speaker without cutting the song that plays.
- **Weather and the lunar date** come from the weather and lunar services above.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| A config change has no effect | The service was not restarted | Restart xiaozhi-server. |
| STT writes a sentence over noise | A hallucination on background noise or a fan | `speech_rate.py` drops a transcript longer than its voice. Move the mic away from the noise. |
| TTS playback stutters | Weak 2.4 GHz Wi-Fi | Move the device closer to the router. |
| "No such device" replies | Server not restarted, or the device has not reconnected | Restart and wait for the reconnect. |
| The time is off by an hour | Wrong `timezone_offset` | Set the right offset and reboot the device. |

Logs: `xiaozhi-esp32-server/main/xiaozhi-server/tmp/server.log` for the server, and
`/tmp/robot-*.log` for the services that launchd runs (STT in `/tmp/robot-stt.log`). The log viewer
(`services/log_web.py`, port 8009) tails them all in the browser.

---

## Repository layout

```
robot-esp32/
├─ README.md                     this file
├─ SETUP.md                      the full install guide
├─ start_all.sh, stop_all.sh     load and unload the launchd agents
├─ run_server.sh                 run xiaozhi-server alone
├─ build_*.sh                    one-time environment helpers
├─ docs/                         design notes and plans
├─ services/                     this project's own services
│  ├─ stt_server.py              STT :8001
│  ├─ speech_rate.py             drops transcripts longer than their voice
│  ├─ weather_server.py, lunar_server.py, news_server.py, ...
│  ├─ tests/                     tests for the services
│  └─ requirements*.txt          dependencies per environment
└─ xiaozhi-esp32-server/         vendored upstream server (see below)
   └─ main/xiaozhi-server/
      ├─ app.py                  the core server
      ├─ data/.config.example.yaml   copy to .config.yaml and fill in
      └─ plugins_func/functions/     home-control, music and news tools
```

---

## The vendored server

`xiaozhi-esp32-server/main/xiaozhi-server/` comes from the upstream
[xinnan-tech/xiaozhi-esp32-server](https://github.com/xinnan-tech/xiaozhi-esp32-server) project.
Only the core server is kept. The upstream admin console, mobile app and Live2D avatar were removed
as unused. Upstream maintains its documentation, mostly in Chinese with some English versions such
as `README_en.md`, and this repository does not rewrite it. This project's own code and docs
(`README.md`, `SETUP.md`, `services/`) are in English.

## License

The vendored server keeps its own license (`xiaozhi-esp32-server/LICENSE`). This project's own code
declares no license yet.
