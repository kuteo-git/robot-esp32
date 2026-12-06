"""E2E (fake providers): a question asked 16-25 s after the previous one.

close_connection_no_voice_time is 15 in the live config. A session with no audio streaming
(the R1 idle between questions) must still answer a typed question 16-17 s later, with the same
dialogue history, and the server must not have closed or half-closed the socket meanwhile.
Takes ~18 s of real time on purpose.
Run: services/.venv-xiaozhi/bin/python tests/test_qa_e2e_gap.py
"""
import os, sys, asyncio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qa_harness import *  # noqa


async def main():
    llm = FakeLLM(lambda u, n, d: f"Trả lời số {n}.")
    async with QAServer(llm, {"close_connection_no_voice_time": 15}) as srv:
        dev = await srv.connect()
        await dev.say("câu một")
        await dev.until_tts_stop()
        await asyncio.sleep(16.2)
        assert not dev.closed, "server closed an idle session before its timeout"
        mark = len(dev.inbox)
        await dev.say("câu hai")
        await dev.until_tts_stop(since=mark, timeout=8)
        assert dev.texts_spoken(mark) == ["Trả lời số 2"], dev.brief()
        users = [m["content"] for m in llm.dialogues[1] if m["role"] == "user"]
        assert users[-2:] == ["câu một", "câu hai"], users
        await dev.close()

if __name__ == "__main__":
    run(main(), timeout=40)
    print("ok")
