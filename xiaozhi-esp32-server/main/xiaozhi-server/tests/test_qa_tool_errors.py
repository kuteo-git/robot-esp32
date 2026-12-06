"""A tool that raises is answered with a short Vietnamese line, not its exception (QA Q3).

When a tool raises, or the LLM passes it an argument it does not take (an LLM hallucinating
`{"city": "Huế", "foo": 1}` is routine), the executors used to return ERROR with str(e) as the
response, and the R1 said "qa_weather() got an unexpected keyword argument 'foo'". The details
belong in the log; the household hears TOOL_FAILED_LINE.

Run: services/.venv-xiaozhi/bin/python tests/test_qa_tool_errors.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qa_harness import *  # noqa
from plugins_func.register import TOOL_FAILED_LINE


async def main():
    def script(u, n, d):
        if any(m.get("role") == "tool" for m in d[-2:]):
            return "Xong."
        if u == "boom":
            return [("tool", "qa_boom", "{}")]
        return [("tool", "qa_weather", '{"city":"Huế","foo":1}')]
    llm = FakeLLM(script)
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        bad, missing = [], []
        for q in ("boom", "arg"):
            m = len(dev.inbox)
            await dev.say(q)
            await dev.until_tts_stop(since=m)
            spoken = dev.texts_spoken(m)
            for t in spoken:
                if any(w in (t or "") for w in ("exploded", "unexpected keyword", "argument")):
                    bad.append(t)
            if TOOL_FAILED_LINE.rstrip("!.") not in " ".join(t or "" for t in spoken):
                missing.append((q, spoken))
        assert not bad, f"exception text was spoken to the household: {bad}"
        assert not missing, f"the failure line was not spoken: {missing}"
        await dev.close()

if __name__ == "__main__":
    run(main())
    print("ok")
