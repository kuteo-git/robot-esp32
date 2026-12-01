"""Point the R1 dlna_dmr entry at a freshly discovered description URL and reload it.

Deploy to HA's /config/pyscript/ (Samba), then POST /api/services/pyscript/reload. The Phicomm R1's
Platinum UPnP renderer binds a DYNAMIC port that changes on every restart; HA's dlna_dmr entry stores
a fixed URL and only rediscovers via its slow periodic SSDP scan, so after a port move media_player.r1
can sit 'unavailable' for minutes. r1_watchdog discovers the live URL by SSDP and calls this service to
recover HA in ~5s -- no HA restart, no Samba at runtime.

Requires pyscript `hass_is_global: true` (so `hass` is in scope).
"""


@service
def r1_fix_dlna_url(entry_id=None, url=None):
    """yaml
name: R1 fix DLNA url
description: Point a dlna_dmr config entry at a new device description URL and reload it.
fields:
  entry_id:
    description: The dlna_dmr config entry id.
    required: true
  url:
    description: The live device description URL discovered via SSDP.
    required: true
"""
    if not entry_id or not url:
        log.warning("r1_fix_dlna_url: entry_id and url are both required")
        return
    entry = hass.config_entries.async_get_entry(entry_id)
    if entry is None:
        log.warning(f"r1_fix_dlna_url: no config entry {entry_id}")
        return
    if entry.data.get("url") != url:
        hass.config_entries.async_update_entry(entry, data={**entry.data, "url": url})
    service.call("homeassistant", "reload_config_entry", entry_id=entry_id)
    log.info(f"r1_fix_dlna_url: entry={entry_id} url={url}")
