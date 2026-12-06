"""A question the user cut off is answered in the history by what the speaker had said of it.

Barge-in and abort made the old turn return before it wrote its reply, so the next request
carried two user messages in a row: the LLM then answered both, or the old one instead of the
new. The new turn closes the old question with the words already spoken ("…" when none were).

Run: services/.venv-xiaozhi/bin/python tests/test_interrupted_turn_history.py
"""
import asyncio, os, sys, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qa_harness import *  # noqa


def _turns(dialogue):
    """(role, text) of the real conversation: no system prompt, no injected few-shot."""
    out = []
    for m in dialogue:
        if m["role"] == "system" or m.get("tool_calls") or m["role"] == "tool":
            continue
        out.append((m["role"], m.get("content") or ""))
    return out[-4:]


def _no_two_user_in_a_row(turns):
    roles = [r for r, _ in turns]
    return all(not (a == b == "user") for a, b in zip(roles, roles[1:]))


async def abort_then_new_question():
    def script(u, n, d):
        if n == 1:
            return [("text", "Ngày xửa ngày xưa. "), ("sleep", 0.4), ("text", "Có một con mèo. "), ("sleep", 3),
                    ("text", "Hết chuyện.")]
        return "Được, kể chuyện khác."
    llm = FakeLLM(script)
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        await dev.say("kể chuyện cổ tích")
        await dev.wait_for(lambda ib: any(m.get("type") == "tts" and m.get("state") == "sentence_start" for m in ib))
        mark = len(dev.inbox)
        await dev.abort()
        await dev.until_tts_stop(since=mark)
        mark = len(dev.inbox)
        await dev.say("thôi kể chuyện khác")
        await dev.until_tts_stop(since=mark)
        turns = _turns(llm.dialogues[-1])
        assert _no_two_user_in_a_row(turns), f"the cut-off question has no answer: {turns}"
        assert turns[-1] == ("user", "thôi kể chuyện khác"), turns
        assert turns[-2][0] == "assistant" and "Ngày xửa ngày xưa" in turns[-2][1], turns
        assert "Hết chuyện" not in turns[-2][1], f"words never spoken are in the history: {turns}"
        await dev.close()
    print("  abort: the cut-off question is answered by what was spoken")


async def barge_in_on_a_stalled_stream():
    release = threading.Event()
    def script(u, n, d):
        if n == 1:
            return [("wait", release, 30), ("text", "Muộn quá.")]
        return f"Trả lời {n}."
    llm = FakeLLM(script)
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        await dev.say("câu chậm")
        await asyncio.sleep(0.5)
        mark = len(dev.inbox)
        await dev.say("câu mới")
        await dev.until_tts_stop(since=mark)
        release.set()
        await asyncio.sleep(0.5)
        mark = len(dev.inbox)
        await dev.say("câu ba")
        await dev.until_tts_stop(since=mark)
        turns = _turns(llm.dialogues[-1])
        assert _no_two_user_in_a_row(turns), f"the superseded question has no answer: {turns}"
        assert not any("Muộn quá" in t for _, t in turns), f"the superseded reply reached the history: {turns}"
        await dev.close()
    print("  barge-in: the superseded question is closed, its late reply never lands")


if __name__ == "__main__":
    run_all((abort_then_new_question, barge_in_on_a_stalled_stream))
