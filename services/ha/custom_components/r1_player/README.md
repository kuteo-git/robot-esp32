# R1 Direct Player (HA custom component)

A `media_player` that drives the standalone mp3 player built into the R1's control app
(`info.dourok.voicebot`) over its HTTP API on the **fixed port :8088** (`/api/mp3/*`).

## Why

The R1's DLNA/UPnP MediaRenderer is unusable: it crashes and port-churns, its tiny Platinum
connection pool floods under HA's polling and then rejects control (`UPnPError 501`), and SSDP
rediscovery from HA is flaky. The control app's own player is a plain `android.media.MediaPlayer`
on a stable port, controlled by the `/api/mp3/*` endpoints this component calls with urllib on an
executor thread. It plays concurrently with the voicebot (no audio focus) and uses its own software
volume, independent of the system STREAM_MUSIC level.

## Deploy

1. Copy this folder to HA: `/config/custom_components/r1_player/`
2. Add to `/config/configuration.yaml`:

   ```yaml
   media_player:
     - platform: r1_player
       name: R1 Direct
       host: 10.25.113.209
   ```
3. Restart Home Assistant. Entity: `media_player.r1_direct`.

## Endpoints used (on the R1 app, port 8088)

- `GET /api/mp3/play?url=<URL>&title=<T>` stream and auto-play
- `GET /api/mp3/{pause,resume,stop}`
- `GET /api/mp3/seek?position_s=<N>`
- `GET /api/mp3/volume?level=<0-100>` the player's own volume
- `GET /api/mp3/state` `{state, position_s, duration_s, url, title, volume}`; state is one of
  `playing|paused|buffering|stopped|ended|error`

## Features / mapping

- Supports: play (resume), pause, stop, play_media, seek, volume_set.
- `play_media` resolves a server-relative id (`/local/tts/x.mp3`) against HA's **internal** URL; the
  LAN speaker cannot reach an external (Nabu Casa / https) URL.
- App `ended`/`stopped`/`error` all map to HA `idle`, so a queue driver (pytube) advances when a song
  finishes.
- The player lives in the R1 app, so an app crash/restart resets it to `stopped`. The nightly reboot
  (r1_watchdog) keeps the device's mediaserver healthy.
