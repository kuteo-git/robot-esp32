"""media_player platform for the R1 Direct player.

Drives the standalone mp3 player built into the R1's control app (info.dourok.voicebot) over its HTTP
API on the FIXED port :8088 (/api/mp3/*), replacing the DLNA renderer, which on this speaker is
hopeless: it crashes and port-churns, its tiny Platinum connection pool floods under HA's polling and
then rejects control (UPnPError 501), and SSDP rediscovery from HA is flaky. The :8088 app player is
a plain android.media.MediaPlayer on a stable port, so this is just urllib HTTP on an executor thread.

configuration.yaml:

    media_player:
      - platform: r1_player
        name: R1 Direct
        host: 10.25.113.209
"""
from __future__ import annotations

from datetime import timedelta
import json
import logging
import os
import time
import urllib.parse
import urllib.request

import voluptuous as vol

from homeassistant.components.media_player import (
    MediaPlayerEntity,
    MediaPlayerEntityFeature,
    MediaPlayerState,
    PLATFORM_SCHEMA,
)
from homeassistant.const import CONF_HOST, CONF_NAME
from homeassistant.util import dt as dt_util
import homeassistant.helpers.config_validation as cv

_LOGGER = logging.getLogger(__name__)

CONF_UDN = "udn"  # accepted but unused now (kept so existing configuration.yaml validates)
DEFAULT_NAME = "R1 Direct"
APP_PORT = 8088
# Short enough that a queue driver (pytube_player) hears an announcement end within a few seconds and
# takes its song back; /api/mp3/state is a cheap local read on the speaker.
SCAN_INTERVAL = timedelta(seconds=3)
STARTED_WAIT_S = 5
# The Mac runs pytube on :114 and, unlike this HA host, has a healthy link to the R1. We hand it the
# clip's HA URL and it fetches + pushes to the speaker. See pytube_api.py /relay.
RELAY_URL = "http://10.25.113.151:114/relay"

PLATFORM_SCHEMA = PLATFORM_SCHEMA.extend(
    {
        vol.Required(CONF_HOST): cv.string,
        vol.Optional(CONF_UDN): cv.string,
        vol.Optional(CONF_NAME, default=DEFAULT_NAME): cv.string,
    }
)

SUPPORT = (
    MediaPlayerEntityFeature.PLAY
    | MediaPlayerEntityFeature.PAUSE
    | MediaPlayerEntityFeature.STOP
    | MediaPlayerEntityFeature.PLAY_MEDIA
    | MediaPlayerEntityFeature.VOLUME_SET
    | MediaPlayerEntityFeature.SEEK
    # Declare announcement support: callers (the TTS script) pass announce=True. Without this flag
    # HA runs its own announcement fallback for the unsupported player, which hangs this one. With it,
    # HA just hands us async_play_media and we play the clip like any other media.
    | MediaPlayerEntityFeature.MEDIA_ANNOUNCE
)

# App player state -> HA state. ended/stopped map to IDLE so a queue driver (pytube) advances on
# "song finished"; error also maps to IDLE so it retries/skips rather than wedging the entity.
_STATE = {
    "playing": MediaPlayerState.PLAYING,
    "paused": MediaPlayerState.PAUSED,
    "buffering": MediaPlayerState.BUFFERING,
    "stopped": MediaPlayerState.IDLE,
    "ended": MediaPlayerState.IDLE,
    "error": MediaPlayerState.IDLE,
}


async def async_setup_platform(hass, config, async_add_entities, discovery_info=None):
    async_add_entities([R1Player(config[CONF_HOST], config[CONF_NAME])], update_before_add=True)


class R1Device:
    """Sync HTTP client for the app's /api/mp3 player (fixed :APP_PORT). Runs on an executor thread."""

    def __init__(self, host):
        self.host = host

    def _get(self, path):
        url = "http://%s:%d/api/mp3/%s" % (self.host, APP_PORT, path)
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Connection": "close"}),
                                    timeout=5) as r:
            return r.read().decode()

    def play(self, url, title):
        q = urllib.parse.urlencode({"url": url, "title": title})
        try:
            self._get("play?" + q)
        except Exception as e:
            _LOGGER.warning("R1 mp3 play failed: %s", e)

    def relay_play(self, src_url, title):
        """Ask the Mac relay to fetch src_url and push it to this R1 (Mac<->R1 link is healthy)."""
        q = urllib.parse.urlencode({
            "src": src_url, "target": "%s:%d" % (self.host, APP_PORT), "title": title or "R1"})
        with urllib.request.urlopen(
                urllib.request.Request(RELAY_URL + "?" + q, headers={"Connection": "close"}),
                timeout=70) as r:
            return r.read().decode()

    def push_file(self, path, title):
        """PUSH the clip to the R1 (POST body = the audio), read here (HA-local) and sent on the
        reliable inbound path to :8088. Retries: the TTS file is (re)generated just before this call,
        so a first read can catch it mid-write and the R1 answers {"ok":false,"short body"} (HTTP 200,
        no exception) -- re-read and resend until it reports ok."""
        url = "http://%s:%d/api/mp3/push?title=%s" % (
            self.host, APP_PORT, urllib.parse.quote(title or "R1", safe=""))
        last = ""
        for attempt in range(3):
            with open(path, "rb") as fh:
                data = fh.read()
            req = urllib.request.Request(
                url, data=data, method="POST",
                headers={"Content-Type": "application/octet-stream", "Connection": "close"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    body = r.read().decode()
                if '"ok":true' in body:
                    return body
                last = body
            except Exception as e:
                last = str(e)
            time.sleep(0.4)
        raise RuntimeError("push_file failed after retries: %s" % last)

    def _cmd(self, path):
        try:
            self._get(path)
        except Exception as e:
            _LOGGER.debug("R1 mp3 %s failed: %s", path, e)

    def pause(self):
        self._cmd("pause")

    def resume(self):
        self._cmd("resume")

    def stop(self):
        self._cmd("stop")

    def seek(self, seconds):
        self._cmd("seek?position_s=%d" % int(seconds))

    def set_volume(self, level):
        self._cmd("volume?level=%d" % int(level))

    def wait_started(self):
        """Until the clip just sent has left "buffering" (a local file prepares in well under a
        second), so the state HA writes after play_media says playing and a caller can seek at once."""
        deadline = time.monotonic() + STARTED_WAIT_S
        while time.monotonic() < deadline:
            s = self.state()
            if s is not None and s.get("state") != "buffering":
                return
            time.sleep(0.25)

    def state(self):
        """Returns the player state dict, or None when the app is unreachable."""
        try:
            return json.loads(self._get("state"))
        except Exception:
            return None


class R1Player(MediaPlayerEntity):
    _attr_should_poll = True
    _attr_supported_features = SUPPORT

    def __init__(self, host, name):
        self._dev = R1Device(host)
        self._attr_name = name
        self._attr_unique_id = "r1_player_%s" % host.replace(".", "_")

    async def async_update(self):
        s = await self.hass.async_add_executor_job(self._dev.state)
        if s is None:
            self._attr_available = False
            return
        self._attr_available = True
        self._attr_state = _STATE.get(s.get("state"), MediaPlayerState.IDLE)
        # Always numbers (0 when unknown), never None: pytube's own media-player monitor throws on a
        # None duration/position, spamming the log and tripping its queue logic.
        dur = s.get("duration_s") or 0
        pos = s.get("position_s") or 0
        self._attr_media_duration = dur
        self._attr_media_position = pos
        self._attr_media_position_updated_at = dt_util.utcnow()
        self._attr_media_title = s.get("title") or None
        vol = s.get("volume")
        self._attr_volume_level = vol / 100.0 if isinstance(vol, (int, float)) else None

    async def async_media_play(self):
        await self.hass.async_add_executor_job(self._dev.resume)

    async def async_media_pause(self):
        await self.hass.async_add_executor_job(self._dev.pause)

    async def async_media_stop(self):
        await self.hass.async_add_executor_job(self._dev.stop)

    async def async_media_seek(self, position):
        await self.hass.async_add_executor_job(self._dev.seek, int(position))

    async def async_set_volume_level(self, volume):
        await self.hass.async_add_executor_job(self._dev.set_volume, max(0, min(100, int(round(volume * 100)))))

    async def async_play_media(self, media_type, media_id, **kwargs):
        title = (kwargs.get("extra") or {}).get("title") or "R1"
        self._attr_media_title = str(title)

        # Resolve the clip to an absolute HA URL (internal -- the LAN hosts can't reach Nabu Casa).
        url = media_id
        if url.startswith("/"):
            base = self.hass.config.internal_url
            if not base:
                from homeassistant.helpers.network import get_url
                base = get_url(self.hass, prefer_external=False, allow_external=False)
            url = base.rstrip("/") + url

        # DIRECT R1<->HA solution (no Mac relay). The Pi's ARP flux is fixed (its Wi-Fi is off), so HA
        # can push straight to the speaker: read the file here and POST it to the R1's inbound endpoint,
        # which plays a local file (robust). /local/<rel> lives at <config>/www/<rel>; strip any ?v=.
        # To revert to the Mac relay, swap push_file for relay_play (or restore media_player.py.relay-backup).
        path = media_id.split("?", 1)[0]
        local = self.hass.config.path("www", path[len("/local/"):]) if path.startswith("/local/") else None
        if local and os.path.isfile(local):
            try:
                await self.hass.async_add_executor_job(self._dev.push_file, local, str(title))
                await self.hass.async_add_executor_job(self._dev.wait_started)
                return
            except Exception as e:
                _LOGGER.warning("R1 push_file failed (%s), falling back to URL fetch", e)

        # Fallback: the R1 fetches the URL itself.
        await self.hass.async_add_executor_job(self._dev.play, url, str(title))
