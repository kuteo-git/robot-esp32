"""A message from a device is logged without the secrets it carries (HA token, LLM key).

Run: services/.venv-xiaozhi/bin/python tests/test_message_log_redacted.py
"""
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.handle.textMessageProcessor import TextMessageProcessor

HELLO = {
    "type": "hello", "version": 1,
    "llm_config": {"type": "openai", "base_url": "http://llm.lan/v1", "model_name": "m", "api_key": "sk-SECRET-1"},
    "ha_config": {"base_url": "http://ha.lan:8123", "token": "eyJSECRET-2", "devices": "Bếp,Đèn,light.x"},
    "nested": [{"access_token": "SECRET-3", "password": "SECRET-4"}],
}


class _Logger:
    def __init__(self):
        self.lines = []

    def bind(self, **kw):
        return self

    def info(self, msg):
        self.lines.append(msg)

    error = info


class _Registry:
    def __init__(self):
        self.seen = []

    def get_handler(self, message_type):
        registry = self

        class Handler:
            async def handle(self, conn, msg):
                registry.seen.append(msg)
        return Handler()


class _Conn:
    def __init__(self):
        self.logger = _Logger()


def _process(message):
    conn, registry = _Conn(), _Registry()
    asyncio.run(TextMessageProcessor(registry).process_message(conn, json.dumps(message, ensure_ascii=False)))
    return "\n".join(conn.logger.lines), registry.seen


def test_the_log_carries_no_secret():
    logged, _ = _process(HELLO)
    for secret in ("sk-SECRET-1", "eyJSECRET-2", "SECRET-3", "SECRET-4"):
        assert secret not in logged, secret


def test_the_log_still_says_what_arrived():
    logged, _ = _process(HELLO)
    assert "hello" in logged and "http://ha.lan:8123" in logged and "light.x" in logged


def test_the_handler_still_gets_the_secrets():
    _, seen = _process(HELLO)
    assert seen[0]["ha_config"]["token"] == "eyJSECRET-2"
    assert seen[0]["llm_config"]["api_key"] == "sk-SECRET-1"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {e!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
