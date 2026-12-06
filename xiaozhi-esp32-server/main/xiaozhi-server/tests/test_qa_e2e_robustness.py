"""E2E (fake providers): odd replies, odd clients, and leaks.

Empty / punctuation-only / emoji-only LLM replies must still close the turn; many questions in a
row; a six-sentence reply arrives in order; audio before hello; a double hello; abort while idle;
a client that vanishes mid-reply; and the thread count after sessions end.
Run: services/.venv-xiaozhi/bin/python tests/test_qa_e2e_robustness.py
"""
import os, sys, asyncio, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qa_harness import *  # noqa


async def odd_replies_still_close_the_turn():
    replies = {"rỗng": "", "chấm": "...", "emoji": "😀😀", "khoảng trắng": "   \n  ", "một chữ": "Ừ",
               "dài": "a" * 600}
    llm = FakeLLM(lambda u, n, d: replies[u])
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        for q in replies:
            mark = len(dev.inbox)
            await dev.say(q)
            await dev.until_tts_stop(since=mark, timeout=8)
            s = [(m.get("type"), m.get("state")) for m in dev.inbox[mark:] if m.get("type") in ("stt", "tts")]
            assert s[0] == ("stt", None) and s[1] == ("tts", "start") and s[-1] == ("tts", "stop"), (q, s)
        await dev.close()


async def many_questions_in_a_row_and_long_reply_in_order():
    sentences = [f"Câu số {i} của bài dài" for i in range(1, 7)]
    llm = FakeLLM(lambda u, n, d: ". ".join(sentences) + "." if u == "dài" else f"Đáp {u}.")
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        for i in range(8):
            mark = len(dev.inbox)
            await dev.say(f"hỏi {i}")
            await dev.until_tts_stop(since=mark)
            assert dev.texts_spoken(mark) == [f"Đáp hỏi {i}"], (i, dev.texts_spoken(mark))
        mark = len(dev.inbox)
        await dev.say("dài")
        await dev.until_tts_stop(since=mark)
        # sentences may be batched into one segment, but none is lost, repeated or reordered
        assert " ".join(dev.texts_spoken(mark)).replace(".", "") == " ".join(sentences), dev.texts_spoken(mark)
        await dev.close()


async def odd_clients():
    llm = FakeLLM(lambda u, n, d: "Ổn.")
    async with QAServer(llm) as srv:
        # audio before hello, then a double hello, then abort while idle
        dev = await srv.connect(hello=False)
        for p in opus_silence(3):
            await dev.send(p)
        await dev.hello()
        await dev.expect_welcome()
        await dev.hello()
        await asyncio.sleep(0.3)
        await dev.abort()
        await dev.until_tts_stop()  # abort answers with a stop even when nothing was playing
        mark = len(dev.inbox)
        await dev.say("chào")
        await dev.until_tts_stop(since=mark)
        assert "Ổn" in dev.texts_spoken(mark), dev.brief()
        await dev.close()
        # a plain HTTP GET on the websocket port answers; a websocket without device-id is told off and closed
        import urllib.request
        body = await asyncio.to_thread(lambda: urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/", timeout=5).read())
        assert b"Server is running" in body, body
        ws = await websockets.connect(f"ws://127.0.0.1:{srv.port}/xiaozhi/v1/")
        first = await asyncio.wait_for(ws.recv(), 5)
        assert isinstance(first, str)
        try:
            await asyncio.wait_for(ws.recv(), 5)
        except websockets.exceptions.ConnectionClosed:
            pass
        await ws.close()


async def device_id_in_query_string_is_accepted():
    llm = FakeLLM(lambda u, n, d: "Có.")
    async with QAServer(llm) as srv:
        ws = await websockets.connect(f"ws://127.0.0.1:{srv.port}/xiaozhi/v1/?device-id=11:22:33:44:55:66&client-id=c")
        await ws.send(json.dumps(R1_HELLO))
        msg = json.loads(await asyncio.wait_for(ws.recv(), 5))
        assert msg["type"] == "hello", msg
        await ws.close()


async def vanishing_client_leaves_no_threads():
    release = threading.Event()
    def script(u, n, d):
        return [("text", "Đang nói dở. "), ("wait", release, 5), ("text", "Không ai nghe.")]
    llm = FakeLLM(script)
    async with QAServer(llm) as srv:
        base = threading.active_count()
        for i in range(3):
            dev = await srv.connect(device_id=f"aa:bb:cc:00:01:0{i}")
            await dev.say("nói đi")
            await dev.wait_for(lambda ib: any(m.get("type") == "tts" and m.get("state") == "sentence_start" for m in ib))
            await dev.ws.close()   # the R1 loses wifi mid-reply
        release.set()
        await asyncio.sleep(0.5)
        # every session's own threads (tts text, tts audio, asr, report, abortable pump) must be gone
        deadline = time.monotonic() + 8
        while threading.active_count() > base + 4 and time.monotonic() < deadline:
            await asyncio.sleep(0.25)
        left = [t.name for t in threading.enumerate() if t.name.startswith("Thread-")]
        assert threading.active_count() <= base + 4, f"{threading.active_count() - base} threads left behind: {left}"
        assert all(h.stop_event.is_set() for h in srv.handlers), "a session was not closed"


if __name__ == "__main__":
    for t in (odd_replies_still_close_the_turn, many_questions_in_a_row_and_long_reply_in_order, odd_clients,
              device_id_in_query_string_is_accepted, vanishing_client_leaves_no_threads):
        try:
            run(t())
            print("ok", t.__name__)
        except BaseException as e:
            print("FAIL", t.__name__, type(e).__name__, e)
