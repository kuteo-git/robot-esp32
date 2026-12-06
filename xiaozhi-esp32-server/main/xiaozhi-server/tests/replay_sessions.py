"""Replay the sessions in a server log through the real server with fake providers.

    services/.venv-xiaozhi/bin/python tests/replay_sessions.py [tmp/server.log] [--last N]

From the log it reads what each device sent (hello, listen, media, abort) and what the LLM did on
each turn (the tools it called, with their arguments), then plays every session back against the
in-process server of qa_harness: the device's messages in order (gaps capped at 0.5 s), the
recorded tool calls, every real tool and media command replaced by a recorder. A turn the speech
model heard is sent as typed text. The log is read at run time; nothing from it is written, so
the household's speech stays on this machine.

Checks per session:
  every question is answered (tts stop), and a probe question after the session is too;
  no request to the LLM holds two user messages in a row, or any Chinese;
  nothing sent to the device is Chinese;
  no unhandled task error, no failed chat turn.
Exit code 1 if any session fails.
"""
import argparse, ast, asyncio, json, os, re, sys, time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qa_harness import *  # noqa
from loguru import logger

LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) - \S+ - (\S+) - \w+ - \S+ - (.*)$")
CJK = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")
FAILURE_LINES = ("Chat turn failed", "LLM stream processing error", "Task exception was never retrieved",
                 "Traceback (most recent call last)")


def parse(path):
    """Sessions as lists of (t, kind, value): ("send", msg), ("heard", msg), ("user", text), ("tool", (name, args)).

    "heard" is a question the speech model heard, to be sent as typed text; "send" is what the device sent."""
    sessions, cur = [], None
    for raw in open(path, encoding="utf-8", errors="replace"):
        m = LINE.match(raw.rstrip("\n"))
        if not m:
            continue
        t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
        mod, msg = m.group(2), m.group(3)
        if mod == "core.connection" and " conn - Headers: " in msg:
            if cur is not None:
                cur["overlap"] = True  # two devices at once: their lines interleave, skip both
            cur = {"events": [], "overlap": cur is not None, "start": m.group(1)}
            sessions.append(cur)
            continue
        if cur is None:
            continue
        ev = cur["events"]
        if mod == "core.connection" and msg == "Connection resources released":
            cur = None
        elif mod == "core.handle.textMessageProcessor":
            mm = re.match(r"Received \w+ message: (\{.*\})$", msg)
            if mm:
                try:
                    ev.append((t, "send", json.loads(mm.group(1))))
                except ValueError:
                    pass
        elif mod == "core.handle.abortHandle" and msg == "Abort message received":
            ev.append((t, "send", {"type": "abort"}))
        elif mod == "core.connection" and msg.startswith("LLM received user message: "):
            text = msg[len("LLM received user message: "):]
            typed = bool(ev) and ev[-1][1] == "send" and ev[-1][2].get("state") == "detect" and ev[-1][2].get("text") == text
            if not typed:
                ev.append((t, "heard", {"type": "listen", "state": "detect", "mode": "manual", "text": text}))
            ev.append((t, "user", text))
        elif mod == "core.providers.tools.unified_tool_manager" and msg.startswith("Execute tool: "):
            mm = re.match(r"Execute tool: (\w+) , params: (.*)$", msg)
            if mm:
                try:
                    args = ast.literal_eval(mm.group(2))
                except (ValueError, SyntaxError):
                    args = {}
                ev.append((t, "tool", (mm.group(1), args)))
    return [s for s in sessions if not s["overlap"] and s["events"]]


class Plan:
    """The LLM side of one session: per user text, the tools it called, one per LLM pass."""

    def __init__(self, events):
        self.turns = {}
        last = None
        for _, kind, v in events:
            if kind == "user":
                last = v
                self.turns.setdefault(v, []).append([])
            elif kind == "tool" and last is not None:
                self.turns[last][-1].append(v)
        self.current = {}

    def script(self, user_text, n, dialogue):
        if dialogue and dialogue[-1].get("role") == "tool":
            tools = self.current.get(user_text) or []
            if tools:
                name, args = tools.pop(0)
                return [("tool", name, json.dumps(args, ensure_ascii=False))]
            return "Xong rồi nè."
        queue = self.turns.get(user_text) or []
        tools = list(queue.pop(0)) if queue else []
        self.current[user_text] = tools
        if tools:
            name, args = tools.pop(0)
            return [("tool", name, json.dumps(args, ensure_ascii=False))]
        return "Dạ, tao nghe nè."


def fake_tools(calls):
    from plugins_func.register import all_function_registry, ActionResponse, Action
    from plugins_func.loadplugins import auto_import_modules
    auto_import_modules("plugins_func.functions")
    for name, item in all_function_registry.items():
        if name == "handle_exit_intent":
            continue
        def fake(*a, _name=name, **k):
            calls.append((_name, k))
            return ActionResponse(Action.REQLLM, result=f"{_name}: xong")
        item.func = fake


def fake_media(calls):
    import inspect
    import core.handle.textHandler.mediaMessageHandler as mh
    for name in dir(mh):
        if name.startswith("handle_media_"):
            def record(conn, *a, _name=name, **k):
                calls.append(_name)
            async def record_async(conn, *a, _name=name, **k):
                calls.append(_name)
            setattr(mh, name, record_async if inspect.iscoroutinefunction(getattr(mh, name)) else record)


def live_functions():
    """The function names the live config enables (names only), else the tracked config's."""
    import yaml
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    for name in ("data/.config.yaml", "config.yaml"):
        path = os.path.join(here, name)
        if os.path.exists(path):
            cfg = yaml.safe_load(open(path, encoding="utf-8")) or {}
            fns = ((cfg.get("Intent") or {}).get("function_call") or {}).get("functions")
            if fns:
                return list(fns)
    return []


def check_dialogues(llm, start):
    problems = []
    for d in llm.dialogues[start:]:
        roles = [m.get("role") for m in d]
        if any(a == b == "user" for a, b in zip(roles, roles[1:])):
            tail = [(m.get("role"), (m.get("content") or "")[:40]) for m in d if m.get("role") != "system"][-4:]
            problems.append(f"two user messages in a row in a request to the LLM: {tail}")
        found = set(CJK.findall(json.dumps(d, ensure_ascii=False)))
        if found:
            problems.append(f"Chinese in a request to the LLM: {''.join(sorted(found))}")
    return sorted(set(problems))


async def replay(session, srv, llm, plan_holder, errors, failures):
    plan = Plan(session["events"])
    plan_holder[0] = plan
    start_llm = len(llm.dialogues)
    errors.clear()
    failures.clear()
    dev = await srv.connect(hello=False)
    problems, prev_t = [], None
    events = session["events"]
    sends = ("send", "heard")
    for i, (t, kind, v) in enumerate(events):
        if kind not in sends:
            continue
        if prev_t is not None:
            await asyncio.sleep(min(max(t - prev_t, 0), 0.5))
        prev_t = t
        mark = len(dev.inbox)
        try:
            await dev.send(v)
        except Exception:
            said_goodbye = any(k == "tool" and val[0] == "handle_exit_intent" for _, k, val in events[:i])
            if not said_goodbye:
                problems.append(f"the server closed the socket before event {i}")
            break
        if v.get("type") == "hello":
            try:
                await dev.expect_welcome()
            except Exception:
                problems.append("no welcome after hello")
        nxt = next(((tt, kk) for tt, kk, _ in events[i + 1:] if kk in sends), None)
        asks = any(kk == "user" for _, kk, _ in events[i + 1:i + 2])
        if asks and (nxt is None or nxt[0] - t >= 1.0) and not dev.closed:
            try:
                await dev.until_tts_stop(since=mark, timeout=12)
            except Exception:
                if not dev.closed:
                    problems.append(f"no answer to {events[i + 1][2]!r}; device got {dev.brief()[-6:]}")
    if not dev.closed:
        mark = len(dev.inbox)
        await asyncio.sleep(0.3)
        try:
            await dev.say("còn đó không")
            await dev.until_tts_stop(since=mark, timeout=12)
        except Exception:
            if not dev.closed:
                problems.append("no answer to the probe after the session")
    spoken = " ".join(m.get("text") or "" for m in dev.inbox)
    if CJK.search(spoken):
        problems.append(f"Chinese sent to the device: {''.join(sorted(set(CJK.findall(spoken))))}")
    await dev.close()
    await asyncio.sleep(0.2)
    problems += check_dialogues(llm, start_llm)
    problems += [f"unhandled task error: {e!r}"[:160] for e in errors]
    problems += [f"log: {f}"[:200] for f in failures]
    return problems


async def main(path, last):
    sessions = parse(path)
    if last:
        sessions = sessions[-last:]
    turns = sum(1 for s in sessions for _, k, _ in s["events"] if k == "user")
    tools = sum(1 for s in sessions for _, k, _ in s["events"] if k == "tool")
    print(f"{len(sessions)} sessions, {turns} questions, {tools} tool calls from {path}")
    calls, media_calls, errors, failures = [], [], [], []
    fake_tools(calls)
    fake_media(media_calls)
    asyncio.get_running_loop().set_exception_handler(lambda l, ctx: errors.append(ctx.get("exception") or ctx.get("message")))
    sink = logger.add(lambda m: failures.append(str(m).strip()) if any(f in str(m) for f in FAILURE_LINES) else None,
                      level="DEBUG")
    plan_holder = [None]
    llm = FakeLLM(lambda u, n, d: plan_holder[0].script(u, n, d))
    overrides = {"Intent": {
                            "function_call": {"type": "function_call", "functions": live_functions()}}}
    failed = 0
    started = time.monotonic()
    try:
        async with QAServer(llm, overrides=overrides) as srv:
            for k, s in enumerate(sessions, 1):
                problems = await replay(s, srv, llm, plan_holder, errors, failures)
                if problems:
                    failed += 1
                    print(f"FAIL session {k} ({s['start']}, {len(s['events'])} events)")
                    for p in problems:
                        print(f"    {p}")
    finally:
        logger.remove(sink)
    print(f"{len(sessions) - failed}/{len(sessions)} sessions clean; {len(calls)} tool calls and "
          f"{len(media_calls)} media commands replayed in {time.monotonic() - started:.0f}s")
    return failed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?", default="tmp/server.log")
    ap.add_argument("--last", type=int, default=0, help="only the last N sessions")
    a = ap.parse_args()
    sys.exit(1 if run(main(a.log, a.last), timeout=3600) else 0)
