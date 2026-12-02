"""media_player platform for the R1 Direct UPnP Player.

All HTTP is urllib on an executor thread (dlna_dmr's aiohttp times out against this old Platinum
server; urllib reaches it 100%). The renderer's port is dynamic, so the device is (re)discovered by
SSDP whenever a call fails.

configuration.yaml:

    media_player:
      - platform: r1_player
        name: R1 Direct
        host: 10.25.113.209
        udn: "uuid:98bb993f2e2b"
"""
from __future__ import annotations

from datetime import timedelta
import json
import logging
import re
import socket
import time
import urllib.error
import urllib.request
from urllib.parse import urljoin
from xml.sax.saxutils import escape
import xml.etree.ElementTree as ET

import voluptuous as vol

from homeassistant.components.media_player import (
    MediaPlayerEntity,
    MediaPlayerEntityFeature,
    MediaPlayerState,
    PLATFORM_SCHEMA,
)
from homeassistant.const import CONF_HOST, CONF_NAME
from homeassistant.helpers.network import get_url
from homeassistant.util import dt as dt_util
import homeassistant.helpers.config_validation as cv

_LOGGER = logging.getLogger(__name__)

CONF_UDN = "udn"
DEFAULT_NAME = "R1 Direct"
RENDERER_ST = "urn:schemas-upnp-org:device:MediaRenderer:1"
# The R1's Platinum UPnP server has a tiny connection pool; frequent polling floods it and then its
# control actions (SetAVTransportURI/Play) start failing with 501. Poll sparingly and close every
# connection immediately.
SCAN_INTERVAL = timedelta(seconds=30)
_CLOSE = {"Connection": "close"}

PLATFORM_SCHEMA = PLATFORM_SCHEMA.extend(
    {
        vol.Required(CONF_HOST): cv.string,
        vol.Required(CONF_UDN): cv.string,
        vol.Optional(CONF_NAME, default=DEFAULT_NAME): cv.string,
    }
)

SUPPORT = (
    MediaPlayerEntityFeature.PLAY
    | MediaPlayerEntityFeature.PAUSE
    | MediaPlayerEntityFeature.STOP
    | MediaPlayerEntityFeature.PLAY_MEDIA
    | MediaPlayerEntityFeature.VOLUME_SET
)
# Volume does NOT work over UPnP here (RenderingControl SetVolume -> 501, GetVolume empty). It does
# work through the self-built control app on a fixed port: GET /api/state -> {"volume": 0-100} and
# POST /api/set?key=volume&value=<0-100>. That app's port, unlike the DLNA renderer's, is stable.
APP_PORT = 8088


async def async_setup_platform(hass, config, async_add_entities, discovery_info=None):
    dev = R1Device(config[CONF_HOST], config[CONF_UDN])
    async_add_entities([R1Player(dev, config[CONF_NAME])], update_before_add=True)


def _tag(xml_text, tag):
    """First <tag>...</tag> text, namespace-agnostic. None if absent."""
    m = re.search(r"<%s[^>]*>(.*?)</%s>" % (tag, tag), xml_text or "", re.S)
    return m.group(1) if m else None


def _unescape(s):
    return (s or "").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"').replace("&amp;", "&")


def _didl_title(meta):
    if not meta:
        return None
    t = _tag(_unescape(meta), "dc:title") or _tag(_unescape(meta), "title")
    return t.strip() if t else None


def _hms_to_secs(s):
    """'H:MM:SS' / 'HH:MM:SS' -> int seconds, or None (NOT_IMPLEMENTED / junk / zero)."""
    if not s or ":" not in s:
        return None
    try:
        parts = [int(p) for p in s.strip().split(":")]
    except ValueError:
        return None
    secs = 0
    for p in parts:
        secs = secs * 60 + p
    return secs if secs > 0 else None


class R1Device:
    """Sync UPnP control of the renderer. Every method here runs on an executor thread."""

    def __init__(self, host, udn):
        self.host = host
        self.udn = udn
        self.location = None
        self.av_control = None
        self.av_type = "urn:schemas-upnp-org:service:AVTransport:1"
        self.rc_control = None
        self.rc_type = "urn:schemas-upnp-org:service:RenderingControl:1"

    def _ssdp_locate(self, timeout=3):
        msg = "\r\n".join(
            ["M-SEARCH * HTTP/1.1", "HOST: 239.255.255.250:1900", 'MAN: "ssdp:discover"',
             "MX: 2", "ST: " + RENDERER_ST, "", ""]).encode()
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
            s.settimeout(timeout)
            s.sendto(msg, ("239.255.255.250", 1900))
            end = time.time() + timeout
            while time.time() < end:
                try:
                    data, addr = s.recvfrom(2048)
                except socket.timeout:
                    break
                except Exception:
                    break
                if addr[0] != self.host or (self.udn and self.udn.encode() not in data):
                    continue
                for line in data.decode(errors="ignore").split("\r\n"):
                    if line.lower().startswith("location:"):
                        return line.split(":", 1)[1].strip()
        finally:
            s.close()
        return None

    def refresh(self):
        """(Re)discover the renderer and its control URLs. True on success."""
        loc = self._ssdp_locate()
        if not loc:
            return False
        try:
            desc = urllib.request.urlopen(
                urllib.request.Request(loc, headers=_CLOSE), timeout=5).read()
            root = ET.fromstring(desc)
        except Exception:
            return False
        ns = "{urn:schemas-upnp-org:device-1-0}"
        av = rc = None
        for svc in root.iter(ns + "service"):
            st = (svc.findtext(ns + "serviceType") or "")
            cu = (svc.findtext(ns + "controlURL") or "")
            if "AVTransport" in st:
                av, self.av_type = urljoin(loc, cu), st
            elif "RenderingControl" in st:
                rc, self.rc_type = urljoin(loc, cu), st
        if not av:
            return False
        self.location, self.av_control, self.rc_control = loc, av, rc
        return True

    def _soap(self, control, service_type, action, body_args):
        env = (
            '<?xml version="1.0"?>'
            '<s:Envelope xmlns:s="http://schemas.xmlsoap.org/soap/envelope/" '
            's:encodingStyle="http://schemas.xmlsoap.org/soap/encoding/"><s:Body>'
            '<u:%s xmlns:u="%s">%s</u:%s></s:Body></s:Envelope>'
            % (action, service_type, body_args, action)
        )
        req = urllib.request.Request(
            control, data=env.encode(), method="POST",
            headers={"Content-Type": 'text/xml; charset="utf-8"',
                     "SOAPACTION": '"%s#%s"' % (service_type, action), **_CLOSE})
        try:
            return urllib.request.urlopen(req, timeout=5).read().decode(errors="ignore")
        except urllib.error.HTTPError as e:
            e.read()  # drain the fault body so the connection closes (Platinum pool is tiny)
            raise

    def call(self, service, action, body_args=""):
        """SOAP call to AVTransport ('AV') or RenderingControl ('RC'); one re-discovery retry."""
        if self.av_control is None and not self.refresh():
            return None
        for attempt in (0, 1):
            control = self.av_control if service == "AV" else self.rc_control
            stype = self.av_type if service == "AV" else self.rc_type
            if control:
                try:
                    return self._soap(control, stype, action, body_args)
                except Exception as e:
                    _LOGGER.debug("R1 %s#%s failed (attempt %d): %s", service, action, attempt, e)
            if attempt == 0 and not self.refresh():
                return None
        return None

    def set_uri_and_play(self, url, didl):
        self.call("AV", "SetAVTransportURI",
                  "<InstanceID>0</InstanceID><CurrentURI>%s</CurrentURI>"
                  "<CurrentURIMetaData>%s</CurrentURIMetaData>" % (escape(url), escape(didl)))
        self.call("AV", "Play", "<InstanceID>0</InstanceID><Speed>1</Speed>")

    def get_volume(self):
        """Volume 0.0-1.0 from the control app (fixed :APP_PORT), or None."""
        try:
            with urllib.request.urlopen(
                    "http://%s:%d/api/state" % (self.host, APP_PORT), timeout=4) as r:
                v = json.loads(r.read().decode()).get("volume")
            return v / 100.0 if isinstance(v, (int, float)) else None
        except Exception:
            return None

    def set_volume(self, pct):
        try:
            urllib.request.urlopen(urllib.request.Request(
                "http://%s:%d/api/set?key=volume&value=%d" % (self.host, APP_PORT, pct),
                method="POST"), timeout=4).close()
        except Exception as e:
            _LOGGER.debug("R1 set_volume failed: %s", e)

    def poll(self):
        """Returns a state dict, or None when the renderer can't be reached."""
        info = self.call("AV", "GetTransportInfo", "<InstanceID>0</InstanceID>")
        if info is None:
            return None
        transport = _tag(info, "CurrentTransportState")
        out = {"transport": transport,
               "title": None, "duration": None, "position": None, "volume": self.get_volume()}
        # Only fetch position/metadata while playing, to keep the renderer's connection count low.
        if transport in ("PLAYING", "PAUSED_PLAYBACK", "PAUSED", "TRANSITIONING"):
            pos = self.call("AV", "GetPositionInfo", "<InstanceID>0</InstanceID>")
            if pos:
                out["title"] = _didl_title(_tag(pos, "TrackMetaData"))
                out["duration"] = _hms_to_secs(_tag(pos, "TrackDuration"))
                out["position"] = _hms_to_secs(_tag(pos, "RelTime"))
        return out


_STATE = {
    "PLAYING": MediaPlayerState.PLAYING,
    "PAUSED_PLAYBACK": MediaPlayerState.PAUSED,
    "PAUSED": MediaPlayerState.PAUSED,
    "TRANSITIONING": MediaPlayerState.BUFFERING,
    "STOPPED": MediaPlayerState.IDLE,
    "NO_MEDIA_PRESENT": MediaPlayerState.IDLE,
}

_DIDL = (
    '<DIDL-Lite xmlns="urn:schemas-upnp-org:metadata-1-0/DIDL-Lite/" '
    'xmlns:dc="http://purl.org/dc/elements/1.1/" '
    'xmlns:upnp="urn:schemas-upnp-org:metadata-1-0/upnp/">'
    '<item id="0" parentID="0" restricted="1">'
    '<dc:title>%s</dc:title>'
    '<upnp:class>object.item.audioItem.musicTrack</upnp:class>'
    '%s'
    '<res protocolInfo="http-get:*:%s:*">%s</res>'
    '</item></DIDL-Lite>'
)


class R1Player(MediaPlayerEntity):
    _attr_should_poll = True
    _attr_supported_features = SUPPORT

    def __init__(self, dev, name):
        self._dev = dev
        self._attr_name = name
        self._attr_unique_id = "r1_player_" + dev.udn.replace("uuid:", "").replace(":", "")

    async def async_update(self):
        info = await self.hass.async_add_executor_job(self._dev.poll)
        if info is None:
            self._attr_available = False
            return
        self._attr_available = True
        self._attr_state = _STATE.get(info["transport"], MediaPlayerState.IDLE)
        self._attr_volume_level = info["volume"]
        if info["title"]:
            self._attr_media_title = info["title"]
        self._attr_media_duration = info["duration"]
        self._attr_media_position = info["position"]
        if info["position"] is not None:
            self._attr_media_position_updated_at = dt_util.utcnow()

    async def async_media_play(self):
        await self.hass.async_add_executor_job(
            self._dev.call, "AV", "Play", "<InstanceID>0</InstanceID><Speed>1</Speed>")

    async def async_media_pause(self):
        await self.hass.async_add_executor_job(
            self._dev.call, "AV", "Pause", "<InstanceID>0</InstanceID>")

    async def async_media_stop(self):
        await self.hass.async_add_executor_job(
            self._dev.call, "AV", "Stop", "<InstanceID>0</InstanceID>")

    async def async_set_volume_level(self, volume):
        pct = max(0, min(100, int(round(volume * 100))))
        await self.hass.async_add_executor_job(self._dev.set_volume, pct)

    async def async_play_media(self, media_type, media_id, **kwargs):
        # Resolve a server-relative URL (e.g. /local/tts/x.mp3) to HA's absolute URL -- the renderer
        # needs a full URL. `announce`/`enqueue` are accepted but just play (the caller orchestrates
        # pause/resume of other content).
        url = media_id
        if url.startswith("/"):
            # Resolve against the INTERNAL url: the speaker is on the LAN and cannot reach an external
            # (Nabu Casa / https) URL, which get_url would otherwise prefer for a media path.
            base = self.hass.config.internal_url
            if not base:
                try:
                    base = get_url(self.hass, prefer_external=False, allow_external=False)
                except Exception:
                    base = get_url(self.hass)
            url = base.rstrip("/") + url
        _LOGGER.debug("R1 play_media resolved url=%s", url)
        extra = kwargs.get("extra") or {}
        title = extra.get("title") or "R1"
        thumb = extra.get("thumb")
        ct = media_type if "/" in str(media_type) else "audio/mpeg"
        art = "<upnp:albumArtURI>%s</upnp:albumArtURI>" % escape(thumb) if thumb else ""
        didl = _DIDL % (escape(str(title)), art, ct, escape(url))
        self._attr_media_title = str(title)
        await self.hass.async_add_executor_job(self._dev.set_uri_and_play, url, didl)
