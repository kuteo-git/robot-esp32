"""Stored memory with a backslash in it must reach the prompt as written.

The memory text was used as an re.sub replacement template, so "C:\\users", "\\u1ea1" or "\\1"
raised re.error while building every request. The memory is reloaded at every session start, so
one such summary broke every later turn until someone edited .memory.yaml by hand.

Run: services/.venv-xiaozhi/bin/python tests/test_memory_backslash.py
"""

import os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.utils.dialogue import Dialogue, Message


def run():
    for memory in ("Lưu file ở C:\\users\\teo", "tên: B\\u1ea1n", "nhóm \\1 và \\g<0>"):
        d = Dialogue()
        d.put(Message(role="system", content="rules\n<context>\n<memory>\n</memory>\n</context>"))
        d.put(Message(role="user", content="chào"))
        msgs = d.get_llm_dialogue_with_memory(memory, {})
        dynamic = msgs[1]["content"]
        assert f"<memory>\n{memory}\n</memory>" in dynamic, f"memory altered: {dynamic!r}"
    print("ALL memory_backslash TESTS PASSED")


if __name__ == "__main__":
    run()
