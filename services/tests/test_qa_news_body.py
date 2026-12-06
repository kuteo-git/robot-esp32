"""POST /stream, /text and /generate answer 400 to a body that is not a usable JSON object (QA Q7).

`await req.json()` raised on "not json" / an empty body and `.get` raised on a list, null, string
or number, so the routes answered 500 with a stack trace in the log.
"""
import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import news_server  # noqa: E402


@pytest.mark.parametrize("path", ["/stream", "/text", "/generate"])
@pytest.mark.parametrize("raw", [b"not json", b"", b"\xff\xfe", b"[1,2]", b"null", b'"x"', b"42",
                                 b'{"categories": 5}', b'{"categories": {"a": 1}}',
                                 b'{"categories": [], "voice": 5}'])
def test_malformed_body_is_a_client_error(path, raw):
    c = TestClient(news_server.app, raise_server_exceptions=False)
    r = c.post(path, content=raw, headers={"content-type": "application/json"})
    assert r.status_code == 400, f"{path} {raw!r} -> {r.status_code}"
    assert r.json()["ok"] is False


def test_a_numeric_voice_is_ignored_not_a_crash(monkeypatch):
    seen = {}

    def fake(order, voice):
        seen["args"] = (order, voice)
        return {"ok": True}
    monkeypatch.setattr(news_server, "_generate_bulletin", fake)
    c = TestClient(news_server.app, raise_server_exceptions=False)
    r = c.post("/generate", json={"categories": [{"key": "the-gioi", "enabled": True}], "voice": 5})
    assert r.status_code == 200 and seen["args"] == (["the-gioi"], "")
