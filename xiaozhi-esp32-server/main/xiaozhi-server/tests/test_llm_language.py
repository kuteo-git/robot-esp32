"""Nothing the server writes into a request to the LLM is Chinese.

Upstream text is Chinese. A Chinese line anywhere in the request (a tool description, a tool
result, the weekday in the system prompt) pulls deepseek into answering in Chinese: the panel
shows "[]" and the speaker reads Chinese (see test_fewshot_language.py for the measured case).

Covered: every plugin a config can enable (its schema and the text it returns), the direct_answer
tool, the tool-limit and closing prompts, the placeholder for an interrupted tool call, the date
facts and fallbacks in the system prompt, IoT tool descriptions. Not covered: mem_local_short and
intent_llm, which the live config does not select; their own prompts are still Chinese.

Run: services/.venv-xiaozhi/bin/python tests/test_llm_language.py
"""
import ast, glob, json, os, re, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

CJK = re.compile(r"[　-〿一-鿿＀-￯]")
LOG_CALLS = {"debug", "info", "warning", "error", "exception", "critical", "print"}

LLM_FACING = [
    *glob.glob(os.path.join(ROOT, "plugins_func/functions/*.py")),
    os.path.join(ROOT, "plugins_func/register.py"),
    os.path.join(ROOT, "core/utils/prompt_manager.py"),
    os.path.join(ROOT, "core/utils/current_time.py"),
    os.path.join(ROOT, "core/utils/dialogue.py"),
    os.path.join(ROOT, "core/handle/receiveAudioHandle.py"),
    os.path.join(ROOT, "core/handle/intentHandler.py"),
    os.path.join(ROOT, "core/providers/tools/device_iot/iot_executor.py"),
    os.path.join(ROOT, "core/handle/textHandler/listenMessageHandler.py"),
    os.path.join(ROOT, "core/handle/helloHandle.py"),
    os.path.join(ROOT, "core/providers/vllm/openai.py"),
]


def chinese_literals(path):
    """String literals with Chinese in them, except log lines and docstrings."""
    tree = ast.parse(open(path, encoding="utf-8").read())
    skip = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if (f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")) in LOG_CALLS:
                skip.update(id(n) for n in ast.walk(node))
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            skip.add(id(node.value))
    return [
        (n.lineno, n.value[:60])
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in skip and CJK.search(n.value)
    ]


def test_llm_facing_sources_have_no_chinese():
    found = {os.path.relpath(p, ROOT): chinese_literals(p) for p in LLM_FACING}
    found = {p: v for p, v in found.items() if v}
    assert not found, "Chinese text that can reach the LLM:\n" + "\n".join(
        f"  {p}:{ln}: {v!r}" for p, items in found.items() for ln, v in items
    )
    print(f"  {len(LLM_FACING)} LLM-facing sources have no Chinese")


def test_prompts_built_in_code_have_no_chinese():
    from core.connection import DIRECT_ANSWER_TOOL, TOOL_LIMIT_PROMPT
    from core.handle.receiveAudioHandle import DEFAULT_END_PROMPT
    from core.utils.current_time import get_current_weekday, get_current_lunar_date
    from core.utils.dialogue import Dialogue, Message

    d = Dialogue()
    d.put(Message(role="user", content="bật đèn"))
    d.put(Message(role="assistant", tool_calls=[{"id": "c1", "type": "function",
                                                 "function": {"name": "hass_set_state", "arguments": "{}"}}]))
    d.put(Message(role="user", content="thôi khỏi"))
    texts = {
        "direct_answer tool": json.dumps(DIRECT_ANSWER_TOOL, ensure_ascii=False),
        "tool-limit prompt": TOOL_LIMIT_PROMPT,
        "closing prompt": DEFAULT_END_PROMPT,
        "weekday": get_current_weekday(),
        "lunar date": get_current_lunar_date(),
        "interrupted tool call": json.dumps(d.get_llm_dialogue(), ensure_ascii=False),
    }
    bad = {k: "".join(sorted(set(CJK.findall(v)))) for k, v in texts.items() if CJK.search(v)}
    assert not bad, f"Chinese in: {bad}"
    print(f"  weekday {texts['weekday']!r}, lunar {texts['lunar date']!r}; prompts are Vietnamese")


if __name__ == "__main__":
    test_llm_facing_sources_have_no_chinese()
    test_prompts_built_in_code_have_no_chinese()
    print("ALL llm_language TESTS PASSED")
