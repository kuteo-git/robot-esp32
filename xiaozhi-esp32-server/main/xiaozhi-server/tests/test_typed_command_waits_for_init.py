"""A command that arrives right after connect waits (briefly) for the session's tools.

The session's components (tools, prompt, few-shot) are built in a worker thread after connect.
The 06:30 alarm's "đọc bản tin" is typed into the session right after hello; when it got there
first, intent handling saw no tools, so it fell through to a plain LLM turn and the bulletin was
not read. startToChat now waits for the components, up to a cap, before handling intent.

Run: services/.venv-xiaozhi/bin/python tests/test_typed_command_waits_for_init.py
"""

import os, sys, time, asyncio, threading

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.handle import receiveAudioHandle


class _Logger:
    def bind(self, **k):
        return self

    def debug(self, *a, **k):
        pass

    info = warning = error = debug


class _Conn:
    def __init__(self):
        self.logger = _Logger()
        self.need_bind = False
        self.max_output_size = 0
        self.client_is_speaking = False
        self.client_listen_mode = "manual"
        self.headers = {"device-id": "r1"}
        self.components_ready = threading.Event()


def _run(conn, cap_ready_after):
    seen = {}

    async def fake_intent(c, text):
        seen["ready"] = c.components_ready.is_set()
        seen["at"] = time.monotonic()
        return True

    receiveAudioHandle.handle_user_intent = fake_intent
    if cap_ready_after is not None:
        threading.Timer(cap_ready_after, conn.components_ready.set).start()
    start = time.monotonic()
    asyncio.run(receiveAudioHandle.startToChat(conn, "đọc bản tin"))
    return seen, seen["at"] - start


def test_waits_for_components():
    seen, waited = _run(_Conn(), 0.3)
    assert seen["ready"], "intent was handled before the session's tools existed"
    assert waited < 1.0, f"waited {waited:.1f}s after the components were ready"
    print(f"  intent handled once the components were ready ({waited:.2f}s)")


def test_wait_is_capped():
    receiveAudioHandle.COMPONENTS_WAIT_S = 0.3
    seen, waited = _run(_Conn(), None)
    assert waited < 1.0, f"a stuck init held the command {waited:.1f}s"
    print("  a stuck init does not hold the command for ever")


if __name__ == "__main__":
    test_waits_for_components()
    test_wait_is_capped()
    print("ALL typed_command_waits_for_init TESTS PASSED")
