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

import logging
import re
import socket
import time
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
import homeassistant.helpers.config_validation as cv

_LOGGER = logging.getLogger(__name__)

CONF_UDN = "udn"
DEFAULT_NAME = "R1 Direct"
RENDERER_ST = "urn:schemas-upnp-org:device:MediaRenderer:1"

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
    | MediaPlayerEntityFeature.VOLUME_SET
    | MediaPlayerEntityFeature.VOLUME_STEP
    | MediaPlayerEntityFeature.PLAY_MEDIA
)


async def async_setup_platform(hass, config, async_add_entities, discovery_info=None):
    dev = R1Device(config[CONF_HOST], config[CONF_UDN])
    async_add_entities([R1Player(dev, config[CONF_NAME])], update_before_add=True)


def _tag(xml_text, tag):
    """First <tag>...</tag> text, namespace-agnostic. None if absent."""
    m = re.search(r"<%s[^>]*>(.*?)</%s>" % (tag, tag), xml_text or "", re.S)
    return m.group(1) if m else None


def _didl_title(meta):
    if not meta:
        return None
    # TrackMetaData is DIDL-Lite (often HTML-escaped inside the SOAP body).
    meta = meta.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&").replace("&quot;", '"')
    t = _tag(meta, "dc:title") or _tag(meta, "title")
    return t.strip() if t else None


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
            desc = urllib.request.urlopen(loc, timeout=5).read()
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
                     "SOAPACTION": '"%s#%s"' % (service_type, action)})
        return urllib.request.urlopen(req, timeout=5).read().decode(errors="ignore")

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

    def poll(self):
        """Returns a state dict, or None when the renderer can't be reached."""
        info = self.call("AV", "GetTransportInfo", "<InstanceID>0</InstanceID>")
        if info is None:
            return None
        out = {"transport": _tag(info, "CurrentTransportState"), "volume": None, "title": None}
        rv = self.call("RC", "GetVolume", "<InstanceID>0</InstanceID><Channel>Master</Channel>")
        v = _tag(rv, "CurrentVolume") if rv else None
        if v and v.isdigit():
            out["volume"] = int(v) / 100.0
        pos = self.call("AV", "GetPositionInfo", "<InstanceID>0</InstanceID>")
        if pos:
            out["title"] = _didl_title(_tag(pos, "TrackMetaData"))
        return out


_STATE = {
    "PLAYING": MediaPlayerState.PLAYING,
    "PAUSED_PLAYBACK": MediaPlayerState.PAUSED,
    "PAUSED": MediaPlayerState.PAUSED,
    "TRANSITIONING": MediaPlayerState.BUFFERING,
    "STOPPED": MediaPlayerState.IDLE,
    "NO_MEDIA_PRESENT": MediaPlayerState.IDLE,
}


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
        self._attr_media_title = info["title"]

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
        await self.hass.async_add_executor_job(
            self._dev.call, "RC", "SetVolume",
            "<InstanceID>0</InstanceID><Channel>Master</Channel><DesiredVolume>%d</DesiredVolume>" % pct)

    async def async_play_media(self, media_type, media_id, **kwargs):
        uri = escape(media_id)
        await self.hass.async_add_executor_job(
            self._dev.call, "AV", "SetAVTransportURI",
            "<InstanceID>0</InstanceID><CurrentURI>%s</CurrentURI><CurrentURIMetaData></CurrentURIMetaData>" % uri)
        await self.hass.async_add_executor_job(
            self._dev.call, "AV", "Play", "<InstanceID>0</InstanceID><Speed>1</Speed>")
