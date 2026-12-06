import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core.handle import clientConfig as cc


def run():
    # defaults: no client_config block => everything allowed
    assert cc.client_allows({}, "llm") is True
    assert cc.client_allows({}, "ha") is True
    assert cc.client_allowlist({}) == []

    # master switch off => nothing allowed
    sc = {"client_config": {"enabled": False, "allow_llm": True}}
    assert cc.client_allows(sc, "llm") is False

    # per-feature off
    sc = {"client_config": {"enabled": True, "allow_ha": False}}
    assert cc.client_allows(sc, "ha") is False
    assert cc.client_allows(sc, "llm") is True   # defaults true

    # empty allowlist: only addresses inside the house. The R1 sends its OmniRoute and HA
    # addresses in every hello; anything on the LAN could send a public host instead and have
    # the conversation and the HA token sent there.
    for url in ("http://10.25.113.151:20128/v1", "http://10.25.113.113:8123", "http://192.168.1.2/",
                "http://127.0.0.1:8000", "http://localhost:11434/v1", "http://[::1]:8123",
                "http://[fe80::1]:80", "http://169.254.1.1/"):
        assert cc.host_allowed(url, []) is True, url
    for url in ("https://api.moonshot.ai/v1", "http://8.8.8.8/", "http://evil.com:8123",
                "http://10.25.113.151.evil.com/", "not a url", "", None):
        assert cc.host_allowed(url, []) is False, url

    # allowlist host matching (exact + subdomain)
    assert cc.host_allowed("https://api.moonshot.ai/v1", ["moonshot.ai"]) is True
    assert cc.host_allowed("https://evil.com/v1", ["moonshot.ai"]) is False

    print("ALL client_config TESTS PASSED")


if __name__ == "__main__":
    run()
