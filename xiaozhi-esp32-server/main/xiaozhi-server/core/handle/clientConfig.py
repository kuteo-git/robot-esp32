import ipaddress
from urllib.parse import urlparse

from core.utils.util import is_private_ip


def _cc(server_config):
    return server_config.get("client_config") or {}


def client_allows(server_config, feature):
    """True if client-BYO for `feature` is allowed: master `enabled` AND `allow_<feature>`.
    Missing keys default to True (permissive for this project; operators set them false)."""
    cc = _cc(server_config)
    return bool(cc.get("enabled", True) and cc.get(f"allow_{feature}", True))


def client_allowlist(server_config):
    return _cc(server_config).get("allowlist") or []


# Names that only resolve inside the house: mDNS, the usual router suffixes, RFC 8375.
LAN_SUFFIXES = (".local", ".lan", ".home.arpa", ".internal")


def _inside_the_house(host):
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        return is_private_ip(host)
    if host[0].isdigit():
        return False  # 2130706433, 0x7f.0.0.1: a resolver may read these as a public address
    return "." not in host or host.endswith(LAN_SUFFIXES)


def host_allowed(base_url, allowlist):
    """A client-supplied URL is used only if its host is on the allowlist, or, with no allowlist,
    if it is inside the house: a private, loopback or link-local address, or a LAN-only name
    (homeassistant, homeassistant.local). Any LAN client can send a hello, so a public host would
    receive the conversation or the HA token. Names are judged by their suffix, never resolved:
    a lookup could answer differently when the request is made. A URL that HTTP clients could read
    differently (a backslash, whitespace, a control character, credentials before an "@") is refused:
    `requests` reads "http://evil.example\\@x.local/" as evil.example, urlparse as x.local."""
    if not isinstance(base_url, str) or any(c == "\\" or c.isspace() or ord(c) < 32 for c in base_url):
        return False
    try:
        parts = urlparse(base_url)
        if "@" in parts.netloc:
            return False
        host = (parts.hostname or "").lower().rstrip(".")
    except (TypeError, ValueError, AttributeError):
        return False
    if not host:
        return False
    if not allowlist:
        return _inside_the_house(host)
    for d in allowlist:
        d = (d or "").lower().strip()
        if d and (host == d or host.endswith("." + d)):
            return True
    return False
