# R1 Direct UPnP Player (HA custom component)

A `media_player` that drives the PHICOMM R1's UPnP MediaRenderer **directly over SOAP with urllib**,
bypassing Home Assistant's built-in `dlna_dmr`.

## Why

`dlna_dmr`'s aiohttp HTTP client times out intermittently (~45% of requests) against the R1's old
Platinum UPnP server, so `media_player.r1` flapped `idle`↔`unavailable`. A plain urllib client reaches
the same renderer **100%** of the time (verified from both the Mac and the HA host). This component
does all HTTP with urllib on an executor thread, and rediscovers the renderer's **dynamic port**
(which changes on every renderer restart) by SSDP, so it stays connected when the port moves.

Measured after deploy: `media_player.r1_direct` stable `idle` (0% unavailable over 60s) vs dlna_dmr ~45%.

## Deploy

1. Copy this folder to HA: `/config/custom_components/r1_player/`
2. Add to `/config/configuration.yaml`:

   ```yaml
   media_player:
     - platform: r1_player
       name: R1 Direct
       host: 10.25.113.209
       udn: "uuid:98bb993f2e2b"
   ```
3. Restart Home Assistant. Entity: `media_player.r1_direct`.

## Features / limits

- Supports: play, pause, stop, play_media (SetAVTransportURI + Play), set/step volume.
- State from `GetTransportInfo` (playing / paused / idle), title from `GetPositionInfo`.
- **Volume level is not shown**: the R1's `RenderingControl.GetVolume` returns an empty response
  (the device does not report its volume over UPnP). `SetVolume` is still offered.
- UDN `uuid:98bb993f2e2b` is stable; the HTTP port is not, hence the SSDP rediscovery.
