"""Thinking text between <think> and </think> is dropped from a streamed reply, wherever the tags
fall in the chunks; the words around them are kept.

Run: services/.venv-xiaozhi/bin/python tests/test_think_tags.py
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core.providers.llm.openai.openai import strip_thinking


def spoken(chunks):
    out, active = [], True
    for c in chunks:
        text, active = strip_thinking(c, active)
        out.append(text)
    return "".join(out)


CASES = [
    (["Dạ ", "đèn tắt rồi."], "Dạ đèn tắt rồi."),
    (["<think>hmm</think>Dạ."], "Dạ."),
    (["Ừ <think>hmm</think> xong."], "Ừ  xong."),
    (["<think>a", "b</think>", "Dạ."], "Dạ."),
    (["Ừ<think>a</think>b<think>c</think>d"], "Ừbd"),
    (["<think>a", "</think>Dạ", " nha."], "Dạ nha."),
]


if __name__ == "__main__":
    for chunks, want in CASES:
        got = spoken(chunks)
        assert got == want, f"{chunks}: got {got!r}, want {want!r}"
    print(f"ALL think_tags TESTS PASSED ({len(CASES)} cases)")
