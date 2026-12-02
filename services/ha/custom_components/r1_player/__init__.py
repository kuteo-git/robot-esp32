"""R1 Direct UPnP Player.

A media_player that drives the PHICOMM R1's UPnP MediaRenderer directly over SOAP, bypassing the
built-in dlna_dmr integration. dlna_dmr's aiohttp client times out intermittently against this old
Platinum UPnP server (~45% of the time) while a plain urllib client reaches it 100%, so this
component does all HTTP with urllib on an executor thread. It also rediscovers the renderer's dynamic
port (which changes on every restart) by SSDP, so it keeps working when the port moves.
"""

DOMAIN = "r1_player"
