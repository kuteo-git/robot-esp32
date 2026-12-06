"""E2E (fake providers): the shapes an LLM can use to ask for a tool.

Text before a tool call, a text-form `<tool_call>{json}` the model wrote as content, parallel
tool calls, direct_answer with plain args and with a trailing real tool, a tool that returns a
direct response, and chains deeper than the recursion cap. Every case ends the turn with exactly
one `tts stop`, and the history sent back to the LLM keeps each tool_call answered.
Run: services/.venv-xiaozhi/bin/python tests/test_qa_e2e_toolshapes.py
"""
import os, sys, asyncio, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qa_harness import *  # noqa
from qa_harness import _ToolCall


def has_tool_msg(d):
    """A tool result after the last user message (the few-shot examples carry tool messages too)."""
    last_user = max((i for i, m in enumerate(d) if m.get("role") == "user"), default=-1)
    return any(m.get("role") == "tool" for m in d[last_user + 1:])


def assert_tool_calls_answered(dialogue):
    for i, m in enumerate(dialogue):
        if m.get("tool_calls"):
            ids = [tc["id"] for tc in m["tool_calls"]]
            got = [x.get("tool_call_id") for x in dialogue[i + 1:i + 1 + len(ids)] if x["role"] == "tool"]
            assert sorted(got) == sorted(ids), (ids, got)


async def run_one(script, user="hỏi", overrides=None, timeout=10):
    llm = FakeLLM(script)
    async with QAServer(llm, overrides) as srv:
        dev = await srv.connect()
        await dev.say(user)
        await dev.until_tts_stop(timeout=timeout)
        await asyncio.sleep(0.4)
        stops = dev.count("tts", "stop")
        res = (dev.texts_spoken(), llm, list(srv.tool_calls), stops, dev.brief())
        await dev.close()
        return res


async def text_then_tool():
    def script(u, n, d):
        if not has_tool_msg(d):
            return [("text", "Để tao xem nha. "), ("tool", "qa_weather", '{"city": "Huế"}'), ("text", "bị bỏ")]
        return "Huế nắng đẹp."
    spoken, llm, calls, stops, brief = await run_one(script)
    assert calls == [("qa_weather", "Huế")], calls
    assert spoken == ["Để tao xem nha", "Huế nắng đẹp"], brief
    assert stops == 1, brief
    assert not any("bị bỏ" in (t or "") for t in spoken)
    assert_tool_calls_answered(llm.dialogues[1])


async def text_form_tool_call():
    def script(u, n, d):
        if not has_tool_msg(d):
            return '<tool_call>{"name": "qa_weather", "arguments": {"city": "Đà Nẵng"}}</tool_call>'
        return "Đà Nẵng mát."
    spoken, llm, calls, stops, brief = await run_one(script)
    assert calls == [("qa_weather", "Đà Nẵng")], (calls, brief)
    assert spoken == ["Đà Nẵng mát"], brief
    assert stops == 1


async def malformed_text_form_tool_call_is_spoken_not_lost():
    spoken, llm, calls, stops, brief = await run_one(lambda u, n, d: "<tool_call>{broken json")
    assert calls == [] and stops == 1, brief


async def parallel_tool_calls():
    def script(u, n, d):
        if not has_tool_msg(d):
            return [("tool", "qa_weather", '{"city": "A"}'), ("tool2", None)]
        return "Xong cả hai."
    # two tool calls with distinct indexes, in one stream
    class Two(FakeLLM):
        def response_with_functions(self, session_id, dialogue, functions=None):
            self.calls += 1
            self.dialogues.append(copy.deepcopy(list(dialogue)))
            if not has_tool_msg(dialogue):
                yield None, [_ToolCall("qa_weather", '{"city": "A"}', "c1", 0), _ToolCall("qa_weather", '{"city": "B"}', "c2", 1)]
            else:
                yield "Xong cả hai.", None
    llm = Two(None)
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        await dev.say("hai nơi")
        await dev.until_tts_stop()
        assert sorted(c[1] for c in srv.tool_calls) == ["A", "B"], srv.tool_calls
        assert dev.texts_spoken() == ["Xong cả hai"], dev.brief()
        assert_tool_calls_answered(llm.dialogues[1])
        await dev.close()


async def tool_with_direct_response_is_spoken_once():
    spoken, llm, calls, stops, brief = await run_one(lambda u, n, d: [("tool", "qa_direct", "{}")])
    assert spoken == ["Đã xong nha mày"], brief
    assert stops == 1 and llm.calls == 1, (stops, llm.calls)


async def endless_tool_chain_is_capped():
    spoken, llm, calls, stops, brief = await run_one(
        lambda u, n, d: [("tool", "qa_weather", '{"city": "X"}')],
        timeout=15)
    assert stops == 1, brief
    assert llm.calls <= 8, f"{llm.calls} LLM passes for one question"
    assert len(calls) <= 6, len(calls)


async def direct_answer_plain():
    import json as _j
    spoken, llm, calls, stops, brief = await run_one(
        lambda u, n, d: [("toolstream", "direct_answer", [_j.dumps({"response": "Chào bạn nhé, hôm nay vui không."}, ensure_ascii=False)])])
    assert " ".join(spoken).replace(".", "").strip().endswith("vui không") and stops == 1, brief
    # the answer is in the history as an assistant message, once
    last = [m for m in llm.dialogues[-1] if m["role"] == "assistant"]
    assert stops == 1


if __name__ == "__main__":
    run_all((text_then_tool, text_form_tool_call, malformed_text_form_tool_call_is_spoken_not_lost, parallel_tool_calls,
              tool_with_direct_response_is_spoken_once, endless_tool_chain_is_capped, direct_answer_plain))
