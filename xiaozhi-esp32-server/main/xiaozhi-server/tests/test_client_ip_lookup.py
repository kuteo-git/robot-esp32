"""A session from the LAN does not wait on an IP-location lookup.

Every new session looked the client's IP up at whois.pconline.com.cn (a Chinese site). For a LAN
address it asked about the house's public IP instead, and when the site was slow the R1's hello
was answered 5 s late ("Error getting client ip info ... Read timed out"). That ran inside the
hello handler, on the event loop every device shares. A LAN address has no public location, so
it is not looked up at all; the weather line in the prompt does not depend on it (the weather
service is the house's own). And the hello handler's prompt rebuild runs off the event loop, so
any lookup that does remain cannot stall other sessions.

Run: services/.venv-xiaozhi/bin/python tests/test_client_ip_lookup.py
"""

import os, sys, time, asyncio

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import requests
from core.utils import util
from core.utils.util import get_ip_info, is_private_ip
from core.utils.prompt_manager import PromptManager
from core.utils.cache.manager import cache_manager, CacheType
from core.handle import helloHandle
import plugins_func.functions.get_weather as weather_mod
from plugins_func.register import ActionResponse, Action


class _Logger:
    def bind(self, **k):
        return self

    def debug(self, *a, **k):
        pass

    info = warning = error = debug


OUTBOUND = []


def _no_network(*a, **k):
    # get_ip_info swallows exceptions, so record the call as well as refusing it.
    OUTBOUND.append(a)
    raise AssertionError(f"outbound request made: {a} {k}")


def test_private_addresses():
    for ip in ("10.25.113.209", "192.168.1.5", "172.20.0.3", "127.0.0.1", "127.1.2.3", "::1",
               "fe80::1", "fd12:3456::1", "169.254.10.10", "::ffff:10.0.0.7"):
        assert is_private_ip(ip), f"{ip} should count as private"
    for ip in ("8.8.8.8", "2001:4860:4860::8888", "", "not-an-ip", None):
        assert not is_private_ip(ip), f"{ip!r} should not count as private"
    print("  private address check covers loopback, link-local, ULA and mapped v4")


def test_lan_ip_is_not_looked_up():
    real_get = requests.get
    requests.get = _no_network
    try:
        start = time.monotonic()
        OUTBOUND.clear()
        cache_manager.clear(CacheType.IP_INFO)
        info = get_ip_info("10.25.113.209", _Logger())
        assert not OUTBOUND, f"whois asked about a LAN client: {OUTBOUND}"
        assert time.monotonic() - start < 0.5
        assert info.get("city") in (None, ""), info
    finally:
        requests.get = real_get
    print("  LAN client: no whois request")


def test_prompt_keeps_weather_without_location():
    calls = []

    def fake_weather(conn, period=None, location=None, lang="vi"):
        calls.append(location)
        return ActionResponse(Action.REQLLM, "Trời nắng 33 độ", None)

    real_weather, real_get = weather_mod.get_weather, requests.get
    weather_mod.get_weather, requests.get = fake_weather, _no_network
    try:
        OUTBOUND.clear()
        cache_manager.clear(CacheType.LOCATION)
        cache_manager.clear(CacheType.IP_INFO)
        pm = PromptManager({"prompt_template": "agent-base-prompt-vi.txt"}, _Logger())
        pm.base_prompt_template = "Vị trí: {{local_address}}. Thời tiết: {{weather_info}}."
        conn = type("C", (), {"device_id": None})()
        pm.update_context_info(conn, "10.25.113.209")
        prompt = pm.build_enhanced_prompt("persona", "dev", "10.25.113.209")
    finally:
        weather_mod.get_weather, requests.get = real_weather, real_get
    assert not OUTBOUND, f"whois asked about a LAN client: {OUTBOUND}"
    assert "未知" not in prompt, f"Chinese placeholder in the prompt: {prompt!r}"
    assert "Trời nắng 33 độ" in prompt, f"weather lost from the prompt: {prompt!r}"
    print("  LAN client: prompt keeps the house's weather, no Chinese placeholder")


def test_hello_does_not_block_the_loop():
    class _WS:
        async def send(self, m):
            pass

    class _Conn:
        def __init__(self):
            self.config = {"prompt": "x", "plugins": {}}
            self.logger = _Logger()
            self.websocket = _WS()
            self.welcome_msg = {"type": "hello"}
            self.features = None

        def _init_prompt_enhancement(self, base_prompt=None):
            time.sleep(0.6)  # a slow lookup

    async def scenario():
        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.05)
                ticks += 1

        t = asyncio.create_task(ticker())
        await helloHandle.handleHelloMessage(_Conn(), {"type": "hello", "custom_prompt": "Bạn là Tèo"})
        t.cancel()
        return ticks

    ticks = asyncio.run(scenario())
    assert ticks >= 5, f"event loop stalled during hello's prompt rebuild (ticks={ticks})"
    print("  hello's prompt rebuild leaves the event loop free")


if __name__ == "__main__":
    test_private_addresses()
    test_lan_ip_is_not_looked_up()
    test_prompt_keeps_weather_without_location()
    test_hello_does_not_block_the_loop()
    print("ALL client_ip_lookup TESTS PASSED")
