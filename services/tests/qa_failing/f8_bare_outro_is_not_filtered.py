"""F8: a transcript that is only an outro line is no longer dropped (74c01e7).

The follow-up pass replaced the bare markers "subscribe" and "đăng ký kênh" with whole phrases to
stop blanking "đăng ký kênh Sơn Tùng giúp tao". Whisper-class models invent exactly the short forms
on silence, so a clip of room noise now reaches the chat as "Subscribe" or "Đăng ký kênh" and the R1
answers a ghost. Expected: a transcript that is nothing but the outro is filtered; one that carries a
real object ("đăng ký kênh sơn tùng giúp tao") is kept.

Run: services/.venv-xiaozhi/bin/python services/tests/qa_failing/f8_bare_outro_is_not_filtered.py
Exits non-zero while the bug exists.
"""
import ast, os, sys

SRC = os.path.join(os.path.dirname(__file__), "..", "..", "stt_server.py")
tree = ast.parse(open(SRC, encoding="utf-8").read())
keep = [n for n in tree.body
        if (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "HALLUCINATION_MARKERS" for t in n.targets))
        or (isinstance(n, ast.FunctionDef) and n.name == "_looks_like_hallucination")]
ns = {}
exec(compile(ast.Module(keep, []), SRC, "exec"), ns)
f = ns["_looks_like_hallucination"]

BARE = ["Subscribe", "subscribe!", "Đăng ký kênh", "Đăng kí kênh", "Đừng quên subscribe", "Subscribe nhé",
        "Like share và subscribe"]
REAL = ["đăng ký kênh sơn tùng giúp tao", "subscribe kênh này đi"]

leaked = [t for t in BARE if not f(t)]
blanked = [t for t in REAL if f(t)]
assert not blanked, f"real commands blanked: {blanked}"
assert not leaked, f"bare outros reach the chat: {leaked}"
print("ok")
