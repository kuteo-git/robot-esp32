"""Q-toolerr: a plugin's Python exception text is read out to the household.

Expected: when a tool raises (or the LLM passes it an argument it does not take -- an LLM
hallucinating `{"city": "Huế", "foo": 1}` is routine), the speaker says its normal error line
(system_error_response / "Ui, mạng đang trục trặc..."), never the exception's own message.
Actual: PluginExecutor.execute returns ActionResponse(ERROR, response=str(e)) and
_handle_function_result speaks `result.response` for Action.ERROR, so the R1 says
"qa_weather() got an unexpected keyword argument 'foo'" / "tool exploded" / any
requests ConnectionError text.

Run: services/.venv-xiaozhi/bin/python tests/qa_failing/test_tool_exception_text_spoken.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qa_harness import *  # noqa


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
        bad = []
        for q in ("boom", "arg"):
            m = len(dev.inbox)
            await dev.say(q)
            await dev.until_tts_stop(since=m)
            for t in dev.texts_spoken(m):
                if any(w in (t or "") for w in ("exploded", "unexpected keyword", "argument")):
                    bad.append(t)
        assert not bad, f"exception text was spoken to the household: {bad}"
        await dev.close()

if __name__ == "__main__":
    run(main())
    print("ok")
