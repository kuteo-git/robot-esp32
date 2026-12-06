"""A hello whose `features` is not an object does not poison the session (QA Q5).

handleHelloMessage stored `conn.features` before calling `.get` on it; the handler raised and was
skipped, but conn.features stayed a str, every later chat() raised on `(self.features or {}).get`,
and the household heard the error line for every question until reconnect.

Run: services/.venv-xiaozhi/bin/python tests/test_qa_hello_features.py
"""
import os, sys, asyncio, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qa_harness import *  # noqa


async def malformed_features_leave_the_session_answering():
    llm = FakeLLM(lambda u, n, d: "Còn sống.")
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        for bad in ("x", ["mcp"], 7, True):
            await dev.send(json.dumps({"type": "hello", "features": bad}))
            await asyncio.sleep(0.2)
            m = len(dev.inbox)
            await dev.say("hỏi lại")
            await dev.until_tts_stop(since=m)
            assert "Còn sống" in dev.texts_spoken(m), f"session poisoned by features={bad!r}: {dev.texts_spoken(m)}"
        await dev.close()


if __name__ == "__main__":
    run_all((malformed_features_leave_the_session_answering,))
