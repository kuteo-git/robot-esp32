"""Q-hello: one malformed hello poisons the rest of the session.

Expected: a hello whose `features` is not an object is ignored (like R5 ignores any bad
message), and the next question is answered normally.
Actual: handleHelloMessage stores `conn.features = "x"` BEFORE calling `.get` on it, the handler
raises (R5 logs and skips), but conn.features stays a str; every later chat() does
`(self.features or {}).get("emoji", True)` inside the stream try, raises AttributeError, and the
household hears the error line ("Đầu tao lag xíu rồi") for every question until reconnect.

Run: services/.venv-xiaozhi/bin/python tests/qa_failing/test_malformed_hello_features.py
"""
import os, sys, asyncio
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qa_harness import *  # noqa


async def main():
    llm = FakeLLM(lambda u, n, d: "Còn sống.")
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        await dev.send('{"type": "hello", "features": "x"}')
        await asyncio.sleep(0.3)
        m = len(dev.inbox)
        await dev.say("hỏi lại")
        await dev.until_tts_stop(since=m)
        assert "Còn sống" in dev.texts_spoken(m), f"session poisoned: {dev.texts_spoken(m)}"
        await dev.close()

if __name__ == "__main__":
    run(main())
    print("ok")
