"""The vision endpoint neither freezes the speaker's audio nor answers without a token.

vllm.response() is a blocking LLM call, and it ran inside the aiohttp handler, on the event loop
that carries every device's websocket: one photo question froze audio for the whole LLM call. And
a "Client-Id: web_test_client" header skipped token checking, so anything on the LAN could spend
the vision model.

Runs the real handler on a loopback test server; the vision model is a fake.

Run: services/.venv-xiaozhi/bin/python tests/test_vision_handler.py
"""

import os, sys, time, asyncio

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from aiohttp import web, FormData
from aiohttp.test_utils import TestServer, TestClient
from core.api import vision_handler
from core.utils.auth import AuthToken

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
CONFIG = {
    "server": {"auth_key": "test-secret"},
    "selected_module": {"VLLM": "fake"},
    "VLLM": {"fake": {"type": "fake"}},
}


class _SlowVLLM:
    def response(self, question, image_base64):
        time.sleep(0.6)
        return "một con mèo"


def _form():
    f = FormData()
    f.add_field("question", "đây là gì")
    f.add_field("file", PNG, filename="a.png", content_type="image/png")
    return f


async def _client():
    app = web.Application()
    handler = vision_handler.VisionHandler(CONFIG)
    app.router.add_post("/mcp/vision/explain", handler.handle_post)
    client = TestClient(TestServer(app))
    await client.start_server()
    return client


async def _slow_call_leaves_loop_free():
    client = await _client()
    token = AuthToken(CONFIG["server"]["auth_key"]).generate_token("dev1")
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.05)
            ticks += 1

    t = asyncio.create_task(ticker())
    resp = await client.post(
        "/mcp/vision/explain", data=_form(),
        headers={"Authorization": f"Bearer {token}", "Device-Id": "dev1"},
    )
    body = await resp.json()
    t.cancel()
    await client.close()
    assert body.get("response") == "một con mèo", body
    assert ticks >= 5, f"event loop stalled during the vision call (ticks={ticks})"


async def _test_client_id_needs_token():
    client = await _client()
    resp = await client.post(
        "/mcp/vision/explain", data=_form(), headers={"Client-Id": "web_test_client", "Device-Id": "x"}
    )
    status = resp.status
    await client.close()
    assert status == 401, f"web_test_client without a token got {status}"


if __name__ == "__main__":
    vision_handler.create_instance = lambda t, c: _SlowVLLM()
    asyncio.run(_slow_call_leaves_loop_free())
    print("  a slow vision call leaves the event loop free")
    asyncio.run(_test_client_id_needs_token())
    print("  Client-Id: web_test_client no longer skips the token")
    print("ALL vision_handler TESTS PASSED")
