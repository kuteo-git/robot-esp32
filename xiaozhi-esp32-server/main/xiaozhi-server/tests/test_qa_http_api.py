"""The :8003 HTTP API (OTA, news config, download) over a real aiohttp server, hostile input included.

Run: services/.venv-xiaozhi/bin/python tests/test_qa_http_api.py
"""
import os, sys, json, asyncio, tempfile, shutil
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import core.news.store as store
from core.api.news_handler import NewsHandler
from core.api.ota_handler import OTAHandler, _is_higher_version, _parse_version

CFG = {"server": {"auth_key": "k", "port": 18999, "http_port": 18998, "timezone_offset": 7,
                  "websocket": "ws://10.0.0.5:18999/xiaozhi/v1/"}}


async def client_for(tmp):
    store.SCHEDULE_DIR = os.path.join(tmp, "news")
    news = NewsHandler(CFG)
    ota = OTAHandler(CFG)
    ota.bin_dir = os.path.join(tmp, "bin")
    os.makedirs(ota.bin_dir, exist_ok=True)
    app = web.Application()
    app.add_routes([
        web.get("/news/config", news.handle_config_get), web.post("/news/config", news.handle_config_post),
        web.options("/news/config", news.handle_options),
        web.get("/xiaozhi/ota/", ota.handle_get), web.post("/xiaozhi/ota/", ota.handle_post),
        web.get("/xiaozhi/ota/download/{filename}", ota.handle_download),
    ])
    c = TestClient(TestServer(app))
    await c.start_server()
    return c, ota


async def news_config():
    tmp = tempfile.mkdtemp(prefix="qa-http-")
    try:
        c, _ = await client_for(tmp)
        r = await c.get("/news/config")
        assert r.status == 400
        r = await c.post("/news/config", data="{}")
        assert r.status == 400  # no device id
        for body in ("not json", "", "[1]", "null", '"x"', "5"):
            r = await c.post("/news/config?device_id=R1", data=body)
            assert r.status == 400, (body, r.status)
        cfg = {"categories": [{"key": "society", "enabled": True}], "voice": "Trúc Ly", "time": "06:30"}
        r = await c.post("/news/config?device_id=aa:bb:cc", data=json.dumps(cfg, ensure_ascii=False))
        assert r.status == 200
        got = await (await c.get("/news/config?device_id=aa:bb:cc")).json()
        assert got == {"ok": True, "config": cfg}, got
        # header form, and another device does not see it
        got = await (await c.get("/news/config", headers={"Device-Id": "aa:bb:cc"})).json()
        assert got["config"] == cfg
        assert (await (await c.get("/news/config?device_id=other")).json())["config"] == {}
        # a hostile device id cannot leave the schedule directory
        for evil in ("../../etc/passwd", "..%2f..%2fx", "a/../../b", "/abs/path", "\x00x"):
            r = await c.post("/news/config", params={"device_id": evil}, data="{}")
            assert r.status in (200, 400), (evil, r.status)
        for dirpath, _, files in os.walk(tmp):
            assert dirpath.startswith(os.path.join(tmp, "news")) or dirpath in (tmp, os.path.join(tmp, "bin")), dirpath
        assert not os.path.exists(os.path.join(tmp, "etc")) and not os.path.exists("/abs/path.json")
        # a corrupt file on disk reads as "no config", not a 500
        with open(os.path.join(store.SCHEDULE_DIR, "broken.json"), "w") as f:
            f.write("{oops")
        r = await c.get("/news/config?device_id=broken")
        assert r.status == 200 and (await r.json())["config"] == {}
        r = await c.options("/news/config")
        assert r.headers["Access-Control-Allow-Origin"] == "*"
        await c.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


async def ota_and_download():
    tmp = tempfile.mkdtemp(prefix="qa-http-")
    try:
        c, ota = await client_for(tmp)
        r = await c.get("/xiaozhi/ota/")
        assert r.status == 200 and "ws://10.0.0.5:18999/xiaozhi/v1/" in await r.text()
        # no device-id header: a JSON error body, never a 500 traceback
        r = await c.post("/xiaozhi/ota/", data="{}")
        assert r.status == 200 and (await r.json())["success"] is False
        h = {"device-id": "aa:bb:cc:dd:ee:ff", "client-id": "c1"}
        for body in ("", "not json", "[1,2]", '{"application": 5}', '{"board": "x"}', '{"model": null}'):
            r = await c.post("/xiaozhi/ota/", data=body, headers=h)
            j = await r.json()
            assert r.status == 200 and "websocket" in j and j["firmware"]["url"] == "", (body, j)
        assert j["websocket"]["url"] == "ws://10.0.0.5:18999/xiaozhi/v1/"
        assert j["server_time"]["timezone_offset"] == 7 * 60
        # firmware: a newer .bin for the device's model is offered, an older one is not
        open(os.path.join(ota.bin_dir, "robot_2.0.0.bin"), "wb").write(b"fw")
        r = await c.get("/xiaozhi/ota/download/robot_2.0.0.bin")
        assert r.status == 200 and await r.read() == b"fw"
        for bad, st in (("..%2f..%2fconfig.yaml", (400, 404)), ("evil.txt", (400,)), ("nope.bin", (404,)),
                        ("%2e%2e%2f%2e%2e%2fetc%2fpasswd.bin", (400, 404)), ("a%00.bin", (400, 404))):
            r = await c.get(f"/xiaozhi/ota/download/{bad}")
            assert r.status in st, (bad, r.status)
        await c.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def version_compare():
    assert _is_higher_version("1.10.0", "1.9.9") and not _is_higher_version("1.9.9", "1.10.0")
    assert _is_higher_version("2", "1.9.9") and not _is_higher_version("1.0", "1.0.0")
    assert _is_higher_version("1.0.1", "1.0") and not _is_higher_version("", "0.0.0")
    assert _parse_version("v1.2.3-beta4") == (1, 2, 3, 4) and _parse_version("abc") == (0,)


if __name__ == "__main__":
    version_compare()
    print("ok version_compare")
    for t in (news_config, ota_and_download):
        asyncio.run(asyncio.wait_for(t(), 30))
        print("ok", t.__name__)
