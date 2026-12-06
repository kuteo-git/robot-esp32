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


def host_allowed(base_url, allowlist):
    """A client-supplied URL is used only if its host is on the allowlist, or, with no allowlist,
    if it is an address inside the house (private, loopback, link-local) or localhost. Any LAN
    client can send a hello, so a public host would receive the conversation or the HA token."""
    try:
        host = (urlparse(base_url).hostname or "").lower()
    except (TypeError, ValueError, AttributeError):
        return False
    if not host:
        return False
    if not allowlist:
        return host == "localhost" or is_private_ip(host)
    for d in allowlist:
        d = (d or "").lower().strip()
        if d and (host == d or host.endswith("." + d)):
            return True
    return False
