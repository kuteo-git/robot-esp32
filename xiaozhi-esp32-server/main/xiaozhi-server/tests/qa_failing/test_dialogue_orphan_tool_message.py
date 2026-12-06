"""Q-orphan: a `tool` message with no matching assistant tool_calls is sent to the LLM.

Expected: Dialogue.get_llm_dialogue_with_memory never emits a tool message whose tool_call_id has
no assistant tool_calls before it (OpenAI-shape providers answer 400 for it, and the turn
then fails with the error line).
Actual: it is passed through with a random id. The one producer in the code base is the
intent_llm path (core/handle/intentHandler.py: Message(role="tool", content=text) with no
tool_call_id and no assistant tool_calls). Not on the live path (Intent: function_call), so latent.

Run: services/.venv-xiaozhi/bin/python tests/qa_failing/test_dialogue_orphan_tool_message.py
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from core.utils.dialogue import Dialogue, Message

d = Dialogue()
for m in (Message("system", "S"), Message("user", "a"), Message("tool", "kết quả", tool_call_id="ghost"),
          Message("assistant", "ok")):
    d.put(m)
out = d.get_llm_dialogue()
assert not any(m["role"] == "tool" for m in out), f"orphan tool message reaches the LLM: {out}"
print("ok")
