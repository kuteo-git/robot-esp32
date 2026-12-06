"""What the LLM is sent: system split, memory, few-shot placement, tool-call integrity.

Run: services/.venv-xiaozhi/bin/python tests/test_qa_dialogue.py
"""
import os, sys
from types import SimpleNamespace
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.utils.dialogue import Dialogue, Message


def tc(i):
    return {"id": i, "type": "function", "function": {"name": "f", "arguments": "{}"}}


def build(*msgs):
    d = Dialogue()
    for m in msgs:
        d.put(m)
    return d


def test_system_splits_static_and_dynamic_at_context():
    d = build(Message("system", "RULES <context>time {{current_time}} <memory>\nold\n</memory></context>"),
              Message("user", "hi"))
    out = d.get_llm_dialogue_with_memory("nhớ: cà phê \\1 \\g<0>", {})
    assert out[0] == {"role": "system", "content": "RULES "}
    assert out[1]["role"] == "system" and out[1]["content"].startswith("<context>")
    assert "{{current_time}}" not in out[1]["content"]
    assert "nhớ: cà phê \\1 \\g<0>" in out[1]["content"], "a backslash in memory must survive"
    assert out[-1] == {"role": "user", "content": "hi"}


def test_no_context_marker_gives_one_system_message():
    out = build(Message("system", "plain"), Message("user", "x")).get_llm_dialogue()
    assert [m["role"] for m in out] == ["system", "user"]


def test_no_system_message_does_not_crash():
    out = build(Message("user", "x")).get_llm_dialogue_with_memory("m", None)
    assert out == [{"role": "user", "content": "x"}]


def test_memory_none_keeps_placeholder_and_empty_memory_clears_it():
    s = "A <context><memory>\nX\n</memory></context>"
    assert "X" in build(Message("system", s)).get_llm_dialogue_with_memory(None, {})[1]["content"]
    assert "X" not in build(Message("system", s)).get_llm_dialogue_with_memory("", {})[1]["content"]


def test_speakers_info_appended_and_survives_bad_entries():
    d = build(Message("system", "A <context>c</context>"))
    out = d.get_llm_dialogue_with_memory(None, {"speakers": ["id1,Bố,hay xem tin", "bad", None, 5]})
    c = out[1]["content"]
    assert "- Bố: hay xem tin" in c and c.count("<speakers_info>") == 1, c
    # voiceprint config of the wrong type must not crash a turn
    for vp in (None, "x", 3, [], {"speakers": None}):
        d.get_llm_dialogue_with_memory(None, vp)


def test_fewshot_sits_before_dynamic_system_and_real_turns_after():
    d = build(Message("system", "S <context>c</context>"),
              Message("user", "ví dụ", is_temporary=True), Message("assistant", "đáp ví dụ", is_temporary=True),
              Message("user", "thật"))
    roles = [(m["role"], m.get("content")) for m in d.get_llm_dialogue()]
    assert roles[0][0] == "system" and roles[1] == ("user", "ví dụ") and roles[2] == ("assistant", "đáp ví dụ")
    assert roles[3][0] == "system" and roles[4] == ("user", "thật"), roles


def test_dangling_tool_call_answered_in_place():
    d = build(Message("system", "S"), Message("user", "a"),
              Message("assistant", tool_calls=[tc("c1")]),
              Message("assistant", "xong"), Message("user", "b"))
    out = d.get_llm_dialogue()
    i = next(k for k, m in enumerate(out) if m.get("tool_calls"))
    assert out[i + 1]["role"] == "tool" and out[i + 1]["tool_call_id"] == "c1", out


def test_tool_calls_given_as_objects_are_recognised():
    obj = SimpleNamespace(id="o1", function=SimpleNamespace(name="f", arguments="{}"))
    d = build(Message("system", "S"), Message("user", "a"), Message("assistant", tool_calls=[obj]),
              Message("user", "b"))
    out = d.get_llm_dialogue()
    i = next(k for k, m in enumerate(out) if m.get("tool_calls"))
    assert out[i + 1]["role"] == "tool" and out[i + 1]["tool_call_id"] == "o1"


def test_update_system_message_replaces_or_adds():
    d = Dialogue()
    d.update_system_message("one")
    d.update_system_message("two")
    assert [m.content for m in d.dialogue if m.role == "system"] == ["two"]


def test_unanswered_user_messages_are_kept_in_order():
    d = build(Message("system", "S"), Message("user", "1"), Message("user", "2"))
    assert [m["content"] for m in d.get_llm_dialogue() if m["role"] == "user"] == ["1", "2"]


def test_orphan_tool_messages_never_reach_the_llm():
    # QA Q9: a tool message no assistant tool_calls asked for makes OpenAI-shape providers answer 400.
    # The intent_llm path stores one with no id at all.
    d = build(Message("system", "S"), Message("user", "a"),
              Message("tool", "kết quả", tool_call_id="ghost"), Message("tool", "trần"),
              Message("assistant", "ok"),
              Message("assistant", tool_calls=[tc("c1")]), Message("tool", "thật", tool_call_id="c1"),
              Message("tool", "lần hai", tool_call_id="c1"),
              Message("assistant", tool_calls=[tc("c2")]), Message("user", "b"),
              Message("tool", "trễ", tool_call_id="c2"))
    out = d.get_llm_dialogue()
    tools = [(m["tool_call_id"], m["content"]) for m in out if m["role"] == "tool"]
    assert [t[0] for t in tools] == ["c1", "c2"], out
    assert tools[0][1] == "thật", "an answered call keeps its own result"
    assert [m["content"] for m in out if m["role"] == "assistant" and "content" in m] == ["ok"], out


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
