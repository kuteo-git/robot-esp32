"""E2E (fake providers): what the household feels when something goes wrong.

LLM error before and mid-stream, LLM stall + barge-in, abort mid-reply followed by a new
question, synth failure, a tool that raises, an unknown tool, malformed messages, two devices
at once. In every case the device must get a `tts stop` (else the R1 stays on "đang trả lời")
and the NEXT question must still be answered.
Run: services/.venv-xiaozhi/bin/python tests/test_qa_e2e_faults.py
"""
import os, sys, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qa_harness import *  # noqa

ERR_LINE = None  # filled from config in the tests below


async def then_answers(dev, llm_text="Trả lời lại."):
    mark = len(dev.inbox)
    await dev.say("hỏi lại đi")
    await dev.until_tts_stop(since=mark)
    return mark


async def llm_error_before_stream():
    def script(u, n, d):
        if n == 1:
            return [("raise", RuntimeError("provider down"))]
        return "Trả lời lại."
    llm = FakeLLM(script)
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        await dev.say("câu một")
        await dev.until_tts_stop()
        spoken = dev.texts_spoken()
        err = srv.config["system_error_response"]
        assert any(err.strip(".!?, ") in (t or "") for t in spoken), (err, spoken)
        mark = await then_answers(dev)
        assert "Trả lời lại" in dev.texts_spoken(mark), dev.brief()
        # the failed turn left no unanswered user message behind
        roles = [m["role"] for m in llm.dialogues[1] if m["role"] != "system"]
        assert roles[-1] == "user" and "assistant" in roles, roles
        await dev.close()


async def llm_error_mid_stream():
    def script(u, n, d):
        if n == 1:
            return [("text", "Câu đầu xong rồi. "), ("raise", RuntimeError("stream cut"))]
        return "Ổn rồi."
    llm = FakeLLM(script)
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        await dev.say("câu một")
        await dev.until_tts_stop()
        assert any("Câu đầu xong rồi" in (t or "") for t in dev.texts_spoken()), dev.brief()
        mark = await then_answers(dev)
        assert "Ổn rồi" in dev.texts_spoken(mark), dev.brief()
        await dev.close()


async def stalled_llm_then_barge_in():
    release = threading.Event()
    def script(u, n, d):
        if n == 1:
            return [("text", "Để tao nghĩ đã. "), ("wait", release, 30), ("text", "Muộn quá.")]
        return "Câu mới đây."
    llm = FakeLLM(script)
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        await dev.say("câu chậm")
        await dev.wait_for(lambda ib: any(m.get("type") == "tts" and m.get("state") == "sentence_start" for m in ib))
        mark = len(dev.inbox)
        await dev.abort()
        await dev.until_tts_stop(since=mark)
        # barge-in: the new question is answered while the old stream is still stalled
        mark = len(dev.inbox)
        await dev.say("câu mới")
        await dev.until_tts_stop(since=mark)
        assert "Câu mới đây" in dev.texts_spoken(mark), dev.brief()
        release.set()
        import asyncio
        await asyncio.sleep(0.8)
        later = dev.texts_spoken(mark)
        assert not any("Muộn quá" in (t or "") for t in later), later
        await dev.close()


async def abort_mid_reply():
    def script(u, n, d):
        if n == 1:
            return [("text", "Câu một. "), ("sleep", 0.3), ("text", "Câu hai. "), ("sleep", 0.3),
                    ("text", "Câu ba. "), ("sleep", 0.3), ("text", "Câu bốn.")]
        return "Mới tinh."
    llm = FakeLLM(script)
    FakeTTS.delay = 0.15
    async with QAServer(llm) as srv:
        FakeTTS.delay = 0.15
        dev = await srv.connect()
        await dev.say("kể dài đi")
        await dev.wait_for(lambda ib: any(m.get("type") == "tts" and m.get("state") == "sentence_start" for m in ib))
        mark = len(dev.inbox)
        await dev.abort()
        await dev.until_tts_stop(since=mark)
        import asyncio
        await asyncio.sleep(1.5)
        stray = [t for t in dev.texts_spoken(mark) if t]
        assert stray == [], f"old reply kept speaking after abort: {stray}"
        mark = len(dev.inbox)
        await dev.say("câu mới")
        await dev.until_tts_stop(since=mark)
        assert dev.texts_spoken(mark) == ["Mới tinh"], dev.texts_spoken(mark)
        await dev.close()


async def synth_failure_still_ends_turn():
    llm = FakeLLM(lambda u, n, d: "Câu hỏng BOOM. Câu tốt.")
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        FakeTTS.fail_on = "BOOM"
        await dev.say("nói đi")
        await dev.until_tts_stop(timeout=15)
        FakeTTS.fail_on = None
        mark = await then_answers(dev)
        await dev.close()


async def tool_turn_and_failures():
    def script(u, n, d):
        if u == "thời tiết":
            if n == 1:
                return [("tool", "qa_weather", '{"city": "Huế"}')]
            return "Huế hai mươi lăm độ."
        if u == "làm hỏng":
            return [("tool", "qa_boom", "{}")] if not any(m.get("role") == "tool" for m in d[-2:]) else "Xin lỗi nha."
        if u == "tool lạ":
            return [("tool", "no_such_tool", "{}")] if n < 99 and not any(m.get("role") == "tool" for m in d[-2:]) else "Không có đâu."
        if u == "cắt giữa":
            return [("tool", "qa_weather", '{"city": "Hu')]
        return "Bình thường."
    llm = FakeLLM(script)
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        await dev.say("thời tiết")
        await dev.until_tts_stop()
        assert ("qa_weather", "Huế") in srv.tool_calls, srv.tool_calls
        assert any("Huế hai mươi lăm" in (t or "") for t in dev.texts_spoken()), dev.brief()
        # the tool's result went back to the LLM
        flat = str(llm.dialogues[1])
        assert "25 độ" in flat, flat[-600:]
        for q in ("làm hỏng", "tool lạ", "cắt giữa"):
            mark = len(dev.inbox)
            await dev.say(q)
            await dev.until_tts_stop(since=mark, timeout=12)
        mark = await then_answers(dev)
        await dev.close()


async def malformed_messages_do_not_end_session():
    llm = FakeLLM(lambda u, n, d: "Còn sống.")
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        for bad in ("not json at all", "[1,2,3]", "42", "null", '"str"', "{}", '{"type": 5}',
                    '{"type": "listen"}', '{"type": "listen", "state": "detect"}',
                    '{"type": "listen", "state": "detect", "text": null}',
                    '{"type": "listen", "state": "detect", "text": 12}',
                    '{"type": "listen", "state": "wat"}',
                    '{"type": "nonsense"}', '{"type": "hello"}', '{"type": "hello", "audio_params": 5}',
                    '{"type": "hello", "llm_config": "x", "ha_config": 3}',
                    '{"type": "abort"}', '{"type": "iot", "descriptors": 5}',
                    '{"type": "mcp", "payload": 3}', '{"type": "server", "action": "x"}',
                    b"\x00\x01\x02garbage-opus"):
            try:
                await dev.send(bad)
            except Exception as e:
                raise AssertionError(f"send failed for {bad!r}: {e}")
        import asyncio
        await asyncio.sleep(0.5)
        assert not dev.closed, f"session closed by a malformed message; inbox={dev.brief()}"
        mark = await then_answers(dev)
        assert "Còn sống" in dev.texts_spoken(mark), dev.brief()
        await dev.close()


async def two_devices_at_once():
    def script(u, n, d):
        return [("sleep", 0.2), ("text", f"Trả lời cho {u}.")]
    llm = FakeLLM(script)
    async with QAServer(llm) as srv:
        a = await srv.connect(device_id="aa:aa:aa:00:00:01")
        b = await srv.connect(device_id="bb:bb:bb:00:00:02")
        await a.say("hỏi từ A")
        await b.say("hỏi từ B")
        await a.until_tts_stop()
        await b.until_tts_stop()
        assert a.texts_spoken() == ["Trả lời cho hỏi từ A"], a.texts_spoken()
        assert b.texts_spoken() == ["Trả lời cho hỏi từ B"], b.texts_spoken()
        for d in llm.dialogues:
            users = [m["content"] for m in d if m["role"] == "user"]
            assert not ("hỏi từ A" in users and "hỏi từ B" in users), users
        # A leaves; B keeps going
        await a.close()
        mark = len(b.inbox)
        await b.say("hỏi từ B lần hai")
        await b.until_tts_stop(since=mark)
        assert b.texts_spoken(mark) == ["Trả lời cho hỏi từ B lần hai"], b.texts_spoken(mark)
        await b.close()


if __name__ == "__main__":
    for t in (llm_error_before_stream, llm_error_mid_stream, stalled_llm_then_barge_in, abort_mid_reply,
              synth_failure_still_ends_turn, tool_turn_and_failures, malformed_messages_do_not_end_session,
              two_devices_at_once):
        try:
            run(t())
            print("ok", t.__name__)
        except BaseException as e:
            print("FAIL", t.__name__, type(e).__name__, e)
