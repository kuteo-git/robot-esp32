"""The log never holds a client's credentials.

The websocket handshake was logged at INFO with every header, Authorization included, and the log
is served unauthenticated on the LAN by services/log_web.py (:8009). The OTA handler logged its
request headers the same way at DEBUG.

Run: services/.venv-xiaozhi/bin/python tests/test_log_redacts_secrets.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qa_harness import *  # noqa
from loguru import logger

SECRET = "s3cr3t-bearer-0451"


async def handshake_log_hides_the_token():
    lines = []
    sink = logger.add(lambda m: lines.append(str(m)), level="DEBUG")
    try:
        async with QAServer(FakeLLM(lambda u, n, d: "Ừ.")) as srv:
            dev = await srv.connect(headers={"Authorization": f"Bearer {SECRET}", "Cookie": f"sid={SECRET}"})
            await dev.say("chào")
            await dev.until_tts_stop()
            await dev.close()
    finally:
        logger.remove(sink)
    leaked = [l.strip()[:160] for l in lines if SECRET in l]
    assert not leaked, f"the log holds the client's token: {leaked}"
    assert any("Headers" in l and "device-id" in l for l in lines), "the handshake is no longer logged at all"
    print("  the handshake is logged with its credentials masked")


if __name__ == "__main__":
    run_all((handshake_log_hides_the_token,))
