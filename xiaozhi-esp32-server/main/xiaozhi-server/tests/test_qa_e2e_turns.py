"""E2E (fake providers): ordinary turns over the R1's websocket protocol.

One turn, two turns in a row (the second must carry the first in the LLM dialogue), the exact
message order the device sees, spoken text filtering (markdown, emoji, CJK) and a text-only
hello. Run: services/.venv-xiaozhi/bin/python tests/test_qa_e2e_turns.py
"""
import os, sys, asyncio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qa_harness import *  # noqa


def seq(dev, since=0):
    return [(m.get("type"), m.get("state")) for m in dev.inbox[since:] if m.get("type") in ("stt", "tts")]


async def one_turn():
    llm = FakeLLM(lambda u, n, d: "Chào mày. Hôm nay trời đẹp.")
    async with QAServer(llm) as srv:
        dev = await srv.connect(R1_HELLO)
        welcome = [m for m in dev.inbox if m["type"] == "hello"][0]
        assert welcome["session_id"] and welcome["transport"] == "websocket", welcome
        assert welcome["audio_params"]["sample_rate"] == 16000, welcome
        # the R1's private llm_config was accepted (allow-list passes a LAN address) ...
        assert srv.client_llm_confs and srv.client_llm_confs[0]["base_url"].startswith("http://10.25."), srv.client_llm_confs
        await dev.say("chào buổi sáng")
        got = await dev.until_tts_stop()
        s = seq(dev)
        assert s[0] == ("stt", None), s
        assert s[1] == ("tts", "start"), s
        assert s[-1] == ("tts", "stop"), s
        assert ("tts", "sentence_start") in s
        stt = [m for m in dev.inbox if m["type"] == "stt"][0]
        assert stt["text"] == "chào buổi sáng", stt
        assert dev.texts_spoken() == ["Chào mày", "Hôm nay trời đẹp"], dev.texts_spoken()
        assert dev.audio_frames >= 4, dev.audio_frames
        # the asked-for sentence reached the synth
        assert "Chào mày" in FakeTTS.spoken and "Hôm nay trời đẹp" in FakeTTS.spoken, FakeTTS.spoken
        # the LLM saw the system prompt and the question
        d = llm.dialogues[0]
        assert d[0]["role"] == "system" and d[-1] == {"role": "user", "content": "chào buổi sáng"}, d[-1]
        # a private client must not make the server call out for a whois lookup
        assert not [u for _, u in BLOCKED_REQUESTS if "whois" in u or "pconline" in u], BLOCKED_REQUESTS
        await dev.close()


async def two_turns_in_a_row():
    def script(u, n, d):
        return {1: "Câu trả lời một.", 2: "Câu trả lời hai."}[n]
    llm = FakeLLM(script)
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        await dev.say("câu hỏi một")
        await dev.until_tts_stop()
        mark = len(dev.inbox)
        await dev.say("câu hỏi hai")
        await dev.until_tts_stop(since=mark)
        assert dev.texts_spoken(mark) == ["Câu trả lời hai"], dev.texts_spoken(mark)
        s2 = seq(dev, mark)
        assert s2[0] == ("stt", None) and s2[1] == ("tts", "start") and s2[-1] == ("tts", "stop"), s2
        d2 = [(m["role"], m.get("content")) for m in llm.dialogues[1] if m["role"] in ("user", "assistant")]
        assert ("user", "câu hỏi một") in d2 and ("assistant", "Câu trả lời một.") in d2, d2
        assert d2[-1] == ("user", "câu hỏi hai"), d2
        # the first answer is not spoken again in the second turn
        assert FakeTTS.spoken.count("Câu trả lời một") == 1, FakeTTS.spoken
        await dev.close()


async def spoken_text_is_cleaned():
    reply = "**Đậm** nhé 😀 và [link](http://localhost) đây. Xong rồi."
    llm = FakeLLM(lambda u, n, d: reply)
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        await dev.say("nói đi")
        await dev.until_tts_stop()
        spoken = " ".join(FakeTTS.spoken)
        for bad in ("**", "http", "😀", "]("):
            assert bad not in spoken, (bad, FakeTTS.spoken)
        assert "Đậm" in spoken and "link" in spoken, spoken
        await dev.close()


async def text_only_hello_skips_synth():
    llm = FakeLLM(lambda u, n, d: "Chỉ chữ thôi.")
    async with QAServer(llm) as srv:
        h = dict(R1_HELLO)
        h["text_only"] = True
        dev = await srv.connect(h)
        await dev.say("chào")
        await dev.until_tts_stop()
        assert "Chỉ chữ thôi" in dev.texts_spoken(), dev.brief()
        assert FakeTTS.spoken == [], FakeTTS.spoken
        await dev.close()


async def hello_with_foreign_hosts_is_refused():
    llm = FakeLLM(lambda u, n, d: "ok.")
    async with QAServer(llm) as srv:
        h = dict(R1_HELLO)
        h["llm_config"] = {"base_url": "https://evil.example.com/v1", "api_key": "k", "model_name": "m"}
        h["ha_config"] = {"base_url": "http://evil.example.com:8123", "token": "t"}
        dev = await srv.connect(h)
        assert srv.client_llm_confs == [], srv.client_llm_confs
        assert "home_assistant" not in srv.handlers[0].config.get("plugins", {}), srv.handlers[0].config.get("plugins")
        await dev.close()


async def device_mcp_that_never_answers_does_not_block_chat():
    llm = FakeLLM(lambda u, n, d: "Vẫn nói được.")
    async with QAServer(llm) as srv:
        h = dict(R1_HELLO)
        h["features"] = {"mcp": True}
        dev = await srv.connect(h)
        await dev.wait_for(lambda ib: any(m.get("type") == "mcp" for m in ib), 5)
        init = [m for m in dev.inbox if m.get("type") == "mcp"][0]
        assert init["payload"]["method"] == "initialize", init
        await dev.say("nói đi")
        await dev.until_tts_stop()
        assert dev.texts_spoken() == ["Vẫn nói được"], dev.brief()
        # a garbage reply from the device is skipped, not fatal
        await dev.send({"type": "mcp", "payload": {"jsonrpc": "2.0", "id": 1, "result": "x"}})
        await dev.send({"type": "mcp", "payload": "junk"})
        await asyncio.sleep(0.3)
        assert not dev.closed
        await dev.close()


if __name__ == "__main__":
    run_all((one_turn, two_turns_in_a_row, spoken_text_is_cleaned, text_only_hello_skips_synth,
             hello_with_foreign_hosts_is_refused, device_mcp_that_never_answers_does_not_block_chat))
