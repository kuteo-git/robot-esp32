"""E2E (fake providers): a device that connects and then sends nothing is closed.

The first close is the VAD's "no voice" timer, which runs on audio; a device that sends no audio
at all is closed by the connection's own check, close_connection_no_voice_time + 60 s after its
last activity. Here the setting is made negative so that point comes 2 s in; the check wakes
every 10 s.

Run: services/.venv-xiaozhi/bin/python tests/test_qa_e2e_silent_device_closed.py
"""
import asyncio, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qa_harness import *  # noqa


async def silent_device_is_closed():
    async with QAServer(FakeLLM(lambda u, n, d: "Dạ."), overrides={"close_connection_no_voice_time": -58}) as srv:
        dev = await srv.connect()
        started = time.monotonic()
        while not dev.closed and time.monotonic() - started < 25:
            await asyncio.sleep(0.5)
        assert dev.closed, "a silent device was never closed"
        took = time.monotonic() - started
        assert took < 15, f"closed only after {took:.0f}s"
    print(f"  a silent device is closed by the connection's own timeout ({took:.0f}s)")


if __name__ == "__main__":
    run_all((silent_device_is_closed,), timeout=60)
