"""E2E (fake providers): a tool that answers with Action.RECORD.

play_youtube, play_music and get_news_bulletin answer RECORD: the tool does the work itself, the
LLM is not asked again, and the dialogue keeps the whole call (assistant tool_calls, tool result,
assistant reply) so the next question follows a complete turn.

Run: services/.venv-xiaozhi/bin/python tests/test_qa_e2e_record_tool.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qa_harness import *  # noqa

RECORDED = []


@register_function("qa_record", {"type": "function", "function": {
    "name": "qa_record", "description": "plays a song by itself",
    "parameters": {"type": "object", "properties": {"song": {"type": "string"}}, "required": []}}},
    ToolType.WAIT)
def qa_record(song=""):
    RECORDED.append(song)
    return ActionResponse(Action.RECORD, result="ok", response="Để tao tìm bài đó nha")


OVERRIDES = {"Intent": {"function_call": {"type": "function_call", "functions": ["qa_record", "qa_weather"]}}}


async def record_tool_keeps_the_whole_call():
    def script(u, n, d):
        if u == "mở bài quê hương":
            return [("tool", "qa_record", '{"song": "quê hương"}')]
        return "Dạ."
    llm = FakeLLM(script)
    async with QAServer(llm, overrides=OVERRIDES) as srv:
        dev = await srv.connect()
        mark = len(dev.inbox)
        await dev.say("mở bài quê hương")
        await dev.until_tts_stop(since=mark)
        assert RECORDED == ["quê hương"], RECORDED
        asked = len(llm.dialogues)
        mark = len(dev.inbox)
        await dev.say("cảm ơn nha")
        await dev.until_tts_stop(since=mark)
        assert len(llm.dialogues) == asked + 1, "the LLM was asked again after a RECORD tool"
        turn = [m for m in llm.dialogues[-1] if m.get("role") != "system"][-4:]
        roles = [m.get("role") for m in turn]
        assert roles == ["assistant", "tool", "assistant", "user"], turn
        assert turn[0]["tool_calls"][0]["function"]["name"] == "qa_record", turn[0]
        assert turn[0]["tool_calls"][0]["id"] == turn[1]["tool_call_id"], turn[:2]
        assert turn[1]["content"] == "ok" and turn[2]["content"] == "Để tao tìm bài đó nha", turn
        await dev.close()
    print("  a RECORD tool ends the turn without a second LLM pass and keeps the whole call")


if __name__ == "__main__":
    run_all((record_tool_keeps_the_whole_call,))
