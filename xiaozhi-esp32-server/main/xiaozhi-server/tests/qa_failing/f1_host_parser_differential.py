"""F1: host_allowed() and the HTTP client must agree on which host a URL names.

host_allowed() reads the host with urllib.parse.urlparse; the Home Assistant tools send the token
with `requests` (urllib3). For "http://evil.example\\@x.local/" urlparse says the host is x.local
(everything before the last "@" is userinfo) while urllib3 stops the authority at the backslash and
connects to evil.example. Any LAN device that can send a hello can therefore send the HA token
(ha_config.base_url) or the dialogue to a public host with the ".local" suffix rule satisfied.

Expected: a URL is allowed only if every parser the server uses names an in-house host.
Run from the xiaozhi-server dir: python tests/qa_failing/f1_host_parser_differential.py
Exits non-zero while the bug exists.
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import requests
from urllib3.util import parse_url
from core.handle.clientConfig import host_allowed

URLS = ["http://evil.example\\@x.local/", "http://evil.example:80\\@192.168.1.5/"]


def main():
    bad = []
    for u in URLS:
        sent_to = parse_url(requests.Request("GET", u).prepare().url).host
        if host_allowed(u, []) and not host_allowed(f"http://{sent_to}/", []):
            bad.append((u, "requests connects to", sent_to))
    assert not bad, f"allowed, but sent to a public host: {bad}"
    print("ok")


if __name__ == "__main__":
    main()
