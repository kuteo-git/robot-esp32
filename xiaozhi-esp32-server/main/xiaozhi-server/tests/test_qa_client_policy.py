"""R8 (client-supplied URLs), R21 (private client IP) and the provider loader, adversarially.

The R1's hello carries llm_config / ha_config base URLs. With no allow-list only an address
inside the house may be used; anything that merely LOOKS private must be refused.
Run: services/.venv-xiaozhi/bin/python tests/test_qa_client_policy.py
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import requests
requests.sessions.Session.request = lambda *a, **k: (_ for _ in ()).throw(AssertionError("network used"))

from core.handle.clientConfig import host_allowed, client_allows, client_allowlist
from core.handle.clientLlmConfig import build_client_llm
from core.utils.util import is_private_ip, get_ip_info
from core.utils.provider_loader import load_provider


def test_lan_urls_pass_without_allowlist():
    for u in ("http://10.25.113.151:20128/v1", "http://10.25.113.113:8123", "http://192.168.1.5/x",
              "http://172.16.0.1:1", "http://127.0.0.1:8010", "http://localhost:8123", "http://[::1]:80/",
              "http://169.254.1.1/", "http://[fe80::1]/", "http://[fd00::1]:1/", "HTTP://LOCALHOST/",
              "http://homeassistant.local:8123", "http://homeassistant:8123", "http://nas.lan/",
              "http://ha.home.arpa/", "http://router.internal/", "http://HomeAssistant.Local./"):
        assert host_allowed(u, []), u


def test_lookalikes_and_public_hosts_are_refused():
    for u in ("http://10.25.113.151.evil.com/", "http://evil.com/10.25.113.151", "http://evil.com#@10.0.0.1/",
              "http://10.0.0.1@evil.com/", "http://8.8.8.8/", "https://api.openai.com/v1",
              "http://localhost.evil.com/", "http://0x7f.0.0.1/", "http://homeassistant.local.evil.com/",
              "http://evil.com/x.local", "http://local.evil.com/", "http://lan.evil.com./",
              "http://2130706433/", "http://[2606:4700::1111]/", "http://100.64.0.1/", "", "not a url", "//", None, 42,
              "http://", "file:///etc/passwd"):
        assert not host_allowed(u, []), u


def test_allowlist_is_exact_or_subdomain_only():
    al = ["homeassistant.local", "Example.COM"]
    assert host_allowed("http://homeassistant.local:8123", al)
    assert host_allowed("https://api.example.com/v1", al)
    assert not host_allowed("http://notexample.com", al)
    assert not host_allowed("http://example.com.evil.org", al)
    assert not host_allowed("http://10.0.0.1", al), "a non-empty allowlist replaces the private-address rule"
    assert not host_allowed("http://x.com", [None, "", " "])


def test_client_switches():
    assert client_allows({}, "llm") and client_allows({"client_config": {}}, "ha")
    assert not client_allows({"client_config": {"enabled": False}}, "llm")
    assert not client_allows({"client_config": {"allow_ha": False}}, "ha")
    assert client_allows({"client_config": {"allow_ha": False}}, "llm")
    assert client_allowlist({"client_config": None}) == []


def test_build_client_llm_reasons():
    cfg = {}
    ok = {"base_url": "http://10.25.113.151:20128/v1", "model_name": "m", "api_key": "k"}
    assert build_client_llm("x", cfg)[1] == "no_config"
    assert build_client_llm({}, cfg)[1] == "missing_fields"
    assert build_client_llm({"base_url": "http://10.0.0.1"}, cfg)[1] == "missing_fields"
    assert build_client_llm(dict(ok, type="anthropic"), cfg)[1].startswith("bad_transport")
    assert build_client_llm(dict(ok, base_url="https://evil.com/v1"), cfg)[1] == "host_not_allowed"
    assert build_client_llm(ok, {"client_config": {"allow_llm": False}})[1] == "disabled"


def test_is_private_ip_table():
    for ip in ("10.0.0.1", "192.168.0.9", "172.31.255.255", "127.0.0.1", "127.9.9.9", "::1", "fe80::1",
               "fd12::1", "::ffff:10.0.0.1", "::ffff:192.168.1.1", " 10.0.0.1 ", "169.254.0.1", "0.0.0.0"):
        assert is_private_ip(ip), ip
    for ip in ("8.8.8.8", "1.1.1.1", "172.32.0.1", "2001:4860:4860::8888", "::ffff:8.8.8.8", "", "abc", None,
               "10.0.0", "999.1.1.1"):
        assert not is_private_ip(ip), ip


def test_private_client_makes_no_lookup():
    class L:
        def bind(self, **k): return self
        def error(self, *a, **k): raise AssertionError(a)
        info = warning = debug = error
    for ip in ("10.25.113.209", "127.0.0.1", "::1", "::ffff:10.0.0.9"):
        assert get_ip_info(ip, L()) == {}, ip


def test_public_ip_lookup_failure_is_cheap_and_cached():
    calls = []
    def fake(self, method, url, *a, **k):
        calls.append(url)
        raise requests.exceptions.ConnectTimeout("t")
    requests.sessions.Session.request = fake
    class L:
        def bind(self, **k): return self
        def error(self, *a, **k): pass
        info = warning = debug = error
    assert get_ip_info("8.8.4.4", L()) == {}
    assert get_ip_info("8.8.4.4", L()) == {}
    assert len(calls) == 1, calls  # a failure is cached, not paid for on every session


def test_unknown_provider_type_is_a_clear_error_not_a_path_walk():
    for kind, nested in (("llm", True), ("tts", False), ("asr", False)):
        for bad in ("nope_xyz", "../../etc/passwd", "", "a/b"):
            try:
                load_provider(kind, bad, "X", kind.upper(), nested)
            except ValueError:
                continue
            except Exception as e:
                raise AssertionError(f"{kind}/{bad!r} raised {type(e).__name__}: {e}")
            raise AssertionError(f"{kind}/{bad!r} loaded")


def test_real_providers_load():
    assert load_provider("llm", "openai", "LLMProvider", "LLM", True)
    assert load_provider("tts", "custom", "TTSProvider", "TTS", False)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
