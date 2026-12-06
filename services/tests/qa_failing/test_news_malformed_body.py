"""Q-newsbody: POST /stream, /text and /generate answer 500 (unhandled exception) to a body that
is not a JSON object.

Expected: a client error (400/422) with a reason, like the "no enabled categories" case already
does. Actual: `body = await req.json()` raises JSONDecodeError for "not json" / empty body, and
`body.get(...)` raises AttributeError for a list / null / string / number -> HTTP 500 and a stack
trace in the log. Only our own plugin calls these routes (well-formed), so low severity.

Run: services/.venv-xiaozhi/bin/python -m pytest services/tests/qa_failing/test_news_malformed_body.py
"""
import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import news_server  # noqa: E402


@pytest.mark.parametrize("path", ["/stream", "/text", "/generate"])
@pytest.mark.parametrize("raw", [b"not json", b"", b"[1,2]", b"null", b'"x"', b"42"])
def test_malformed_body_is_a_client_error(path, raw):
    c = TestClient(news_server.app, raise_server_exceptions=False)
    r = c.post(path, content=raw, headers={"content-type": "application/json"})
    assert r.status_code in (400, 422), f"{path} {raw!r} -> {r.status_code}"
