"""The few-shot turns injected before every user message are in Vietnamese.

Upstream ships them in Chinese, with a Chinese closing line ("再见，下次再聊~") right before the
user's first message. deepseek-v4-flash answered short openers ("alo alo", "hi", "hello") in
Chinese 10 times out of 90; the panel showed "[]" and the speaker read Chinese. One Chinese answer
then stays in the history and the next turn follows it (8 of 12 replays). With the same turns in
Vietnamese: 0 of 60.

Run: services/.venv-xiaozhi/bin/python tests/test_fewshot_language.py
"""

import json, os, re, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.connection import ConnectionHandler
from core.utils.dialogue import Dialogue, Message

CJK = re.compile(r"[　-〿一-鿿＀-￯]")


class _Funcs:
    def get_functions(self):
        return [{"function": {"name": n}} for n in ("handle_exit_intent", "direct_answer", "get_weather")]


class _Log:
    def bind(self, **_):
        return self

    def debug(self, *_):
        pass


def test_injected_fewshot_has_no_chinese():
    conn = ConnectionHandler.__new__(ConnectionHandler)
    conn.intent_type = "function_call"
    conn.func_handler = _Funcs()
    conn.logger = _Log()
    conn.dialogue = Dialogue()
    conn.dialogue.put(Message(role="system", content="Bạn là trợ lý."))
    conn._inject_tool_call_fewshot()
    conn.dialogue.put(Message(role="user", content="alo alo"))

    history = conn.dialogue.get_llm_dialogue()
    assert any(m.get("tool_calls") for m in history), "few-shot was not injected"
    text = json.dumps(history, ensure_ascii=False)
    found = sorted(set(CJK.findall(text)))
    assert not found, f"Chinese in the history sent to the LLM: {''.join(found)}"
    print("  injected few-shot is Vietnamese")


if __name__ == "__main__":
    test_injected_fewshot_has_no_chinese()
