"""E2E (fake providers): tools through the real tool handler.

A slow tool past tool_call_timeout, a barge-in during a tool, and the morning alarm's typed
"đọc bản tin" against a fake news service (sentences, an error before the first sentence, an error
midway, an abort in the middle).
Run: services/.venv-xiaozhi/bin/python tests/test_qa_e2e_tools.py
"""
import os, sys, asyncio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qa_harness import *  # noqa
from core.news import store as news_store


async def slow_tool_past_timeout_ends_the_turn():
    def script(u, n, d):
        if any(m.get("role") == "tool" for m in d[-2:]):
            return "Xong rồi nha."
        return [("tool", "qa_slow", '{"secs": 3}')]
    llm = FakeLLM(script)
    async with QAServer(llm, {"tool_call_timeout": 1}) as srv:
        dev = await srv.connect()
        await dev.say("làm việc chậm")
        await dev.until_tts_stop(timeout=10)
        spoken = dev.texts_spoken()
        assert spoken, dev.brief()
        # a timed-out tool is a line in Vietnamese, not silence and not an exception text
        assert not any("Timeout" in (t or "") or "Error" in (t or "") for t in spoken), spoken
        mark = len(dev.inbox)
        await dev.say("hỏi tiếp")
        await dev.until_tts_stop(since=mark, timeout=10)
        await dev.close()


class FakeNews:
    """Fake news service: `events` is the list of dicts it streams; `fail` raises HTTP 503."""
    def __init__(self, events, fail=False, delay=0.0):
        self.events, self.fail, self.delay = events, fail, delay

    def __call__(self, method, url, kw):
        events, fail, delay = self.events, self.fail, self.delay
        class R:
            def raise_for_status(self_):
                if fail:
                    raise requests.exceptions.HTTPError("503")
            def iter_lines(self_, decode_unicode=False):
                for e in events:
                    time.sleep(delay)
                    yield b"data: " + json.dumps(e, ensure_ascii=False).encode()
                    yield b""
        return R()


async def bulletin(events, fail=False, delay=0.0, abort_after=None):
    llm = FakeLLM(lambda u, n, d: "không nên gọi LLM")
    orig = news_store.load_schedule
    news_store.load_schedule = lambda device_id: {"categories": [{"key": "society", "enabled": True}]}
    try:
        async with QAServer(llm) as srv:
            NET_ROUTES["http://127.0.0.1:8014"] = FakeNews(events, fail, delay)
            dev = await srv.connect()
            await dev.say("đọc bản tin")
            if abort_after is not None:
                await dev.wait_for(lambda ib: sum(1 for m in ib if m.get("state") == "sentence_start") >= abort_after, 8)
                mark = len(dev.inbox)
                await dev.abort()
                await dev.until_tts_stop(since=mark)
                await asyncio.sleep(1.0)
            else:
                await dev.until_tts_stop(timeout=12)
            out = (list(dev.inbox), dev.texts_spoken(), llm.calls, srv.config)
            await dev.close()
            return out
    finally:
        news_store.load_schedule = orig


async def bulletin_reads_sentences_and_closes():
    inbox, spoken, calls, _ = await bulletin([
        {"meta": {"start_wav": "/nonexistent/s.wav", "end_wav": "/nonexistent/e.wav", "gap_wav": None}},
        {"text": "Tin thứ nhất."}, {"gap": True}, {"text": "Tin thứ hai."}, {"done": True, "sentences": 2, "chars": 25}])
    assert calls == 0, "the typed command must not go through the LLM"
    assert " ".join(spoken).replace(".", "") == "Tin thứ nhất Tin thứ hai", spoken
    assert [m for m in inbox if m.get("type") == "stt"][0]["text"] == "đọc bản tin"


async def bulletin_service_down_apologises_and_closes():
    inbox, spoken, calls, _ = await bulletin([], fail=True)
    assert any("soạn bản tin không được" in (t or "") for t in spoken), spoken


async def bulletin_error_before_first_sentence_apologises():
    inbox, spoken, calls, _ = await bulletin([{"error": "all sources failed"}])
    assert any("soạn bản tin không được" in (t or "") for t in spoken), spoken


async def bulletin_error_midway_just_stops():
    inbox, spoken, calls, _ = await bulletin([{"meta": {}}, {"text": "Tin thứ nhất."}, {"error": "llm reset"}])
    assert " ".join(spoken).replace(".", "") == "Tin thứ nhất", spoken


async def bulletin_abort_stops_speaking():
    events = [{"meta": {}}] + [{"text": f"Câu {i}."} for i in range(1, 30)] + [{"done": True}]
    FakeTTS.delay = 0.0
    inbox, spoken, calls, _ = await bulletin(events, delay=0.15, abort_after=2)
    assert len(spoken) < 15, f"bulletin kept speaking after an abort: {len(spoken)} sentences"


if __name__ == "__main__":
    for t in (slow_tool_past_timeout_ends_the_turn, bulletin_reads_sentences_and_closes,
              bulletin_service_down_apologises_and_closes, bulletin_error_before_first_sentence_apologises,
              bulletin_error_midway_just_stops, bulletin_abort_stops_speaking):
        try:
            run(t())
            print("ok", t.__name__)
        except BaseException as e:
            print("FAIL", t.__name__, type(e).__name__, e)
