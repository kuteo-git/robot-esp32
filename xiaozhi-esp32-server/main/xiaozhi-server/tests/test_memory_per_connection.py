"""Each connection has its own memory, and the memory summary is about the real conversation.

The server built one memory (and one intent) object at start and handed it to every connection.
init_memory() rewrote its role_id and short_memory, so with the R1 and a second client connected,
one device's memory was saved under the other's id and its prompt got the other's memory; a
client's own llm_config was set on the shared object for everyone.

save_memory() was handed the whole dialogue, Vietnamese few-shot included ("Kể chuyện cho mình
nghe đi", "Bai bai", tool calls read as "Assistant: None"), and its "fewer than two messages"
guard counted the system prompt, so even a wake with no question spent an LLM call (the house's
shared OmniRoute queue) and wrote memory about a user who asked for a story and said bye.

Run: services/.venv-xiaozhi/bin/python tests/test_memory_per_connection.py
"""

import os, sys, asyncio, tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.connection import ConnectionHandler
from core.utils.dialogue import Message
from core.providers.memory.mem_local_short.mem_local_short import MemoryProvider


class _LLM:
    model_name = "fake"
    api_key = "k"

    def __init__(self):
        self.prompts = []

    def response_no_stream(self, system, user, **kw):
        self.prompts.append(user)
        return '{"ok": 1}'


class _Intent:
    def set_llm(self, llm):
        self.llm = llm


def _memory(tmp):
    m = MemoryProvider({}, None)
    m.memory_path = os.path.join(tmp, ".memory.yaml")
    return m


def test_connections_do_not_share_memory(tmp):
    shared_memory, shared_intent = _memory(tmp), _Intent()
    config = {"exit_commands": [], "close_connection_no_voice_time": 15}
    a = ConnectionHandler(config, None, None, _LLM(), shared_memory, shared_intent)
    b = ConnectionHandler(config, None, None, _LLM(), shared_memory, shared_intent)
    a.memory.init_memory(role_id="r1-speaker", llm=a.llm, save_to_file=True)
    b.memory.init_memory(role_id="telegram", llm=b.llm, save_to_file=True)
    assert a.memory.role_id == "r1-speaker", f"A's memory now belongs to {a.memory.role_id}"
    b.intent.set_llm("client llm")
    assert getattr(a.intent, "llm", None) != "client llm", "B's client LLM leaked into A's intent"
    print("  two connections keep their own memory and intent")


def _fewshot():
    return [
        Message(role="system", content="persona"),
        Message(role="user", content="Kể chuyện cho mình nghe đi", is_temporary=True),
        Message(role="assistant", tool_calls=[{"id": "x"}], is_temporary=True),
        Message(role="tool", content="ok", tool_call_id="x", is_temporary=True),
        Message(role="user", content="Bai bai", is_temporary=True),
    ]


def test_wake_without_question_spends_no_llm_call(tmp):
    m = _memory(tmp)
    llm = _LLM()
    m.init_memory(role_id="r1", llm=llm, save_to_file=True)
    asyncio.run(m.save_memory(_fewshot(), "sid"))
    assert not llm.prompts, f"a session with no real question was summarised: {llm.prompts}"
    print("  a session with no real question is not summarised")


def test_summary_reads_only_the_real_turns(tmp):
    m = _memory(tmp)
    llm = _LLM()
    m.init_memory(role_id="r1", llm=llm, save_to_file=True)
    msgs = _fewshot() + [
        Message(role="user", content="Mấy giờ rồi"),
        Message(role="assistant", tool_calls=[{"id": "y"}]),
        Message(role="tool", content="9h", tool_call_id="y"),
        Message(role="assistant", content="Chín giờ rồi mày"),
    ]
    asyncio.run(m.save_memory(msgs, "sid"))
    assert len(llm.prompts) == 1, llm.prompts
    sent = llm.prompts[0]
    assert "Mấy giờ rồi" in sent and "Chín giờ rồi mày" in sent, sent
    for leaked in ("Kể chuyện", "Bai bai", "None", "persona"):
        assert leaked not in sent, f"{leaked!r} reached the memory summary: {sent!r}"
    print("  the summary reads only the real turns")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test_connections_do_not_share_memory(tmp)
        test_wake_without_question_spends_no_llm_call(tmp)
        test_summary_reads_only_the_real_turns(tmp)
    print("ALL memory_per_connection TESTS PASSED")
