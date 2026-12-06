"""The streamed `direct_answer` reply reaches the synth word for word (QA Q1).

The LLM can answer plain chat through the virtual `direct_answer` tool; chat() cuts the growing
`response` argument into slices and queues each slice for TTS. A slice used to be trimmed on its
own, so one ending on a space was glued to the next ("mày,hôm") and one ending on `"` or `]` lost it.

Run: services/.venv-xiaozhi/bin/python tests/test_qa_direct_answer.py
"""
import os, sys, re, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qa_harness import *  # noqa

TEXT = "Xin chào mày, hôm nay trời đẹp lắm nha. Ừ được rồi [cười] đó nghen. Tao nói \"ok\" rồi."


def words(s):
    return re.findall(r"\w+", s)


async def spoken_for(n, ascii_):
    args = json.dumps({"response": TEXT}, ensure_ascii=ascii_)
    pieces = [args[i:i + n] for i in range(0, len(args), n)]
    llm = FakeLLM(lambda u, nn, d: [("toolstream", "direct_answer", pieces)])
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        await dev.say("nói đi")
        await dev.until_tts_stop()
        return " ".join(FakeTTS.spoken)


async def utf8_deltas_keep_every_word():
    bad = []
    for n in (3, 5, 7, 11):
        got = await spoken_for(n, False)
        if words(got) != words(TEXT):
            bad.append((f"utf8 deltas of {n}", got))
    assert not bad, "spoken text differs from what the LLM wrote:\n" + "\n".join(f"  {k}: {v}" for k, v in bad)


if __name__ == "__main__":
    run_all((utf8_deltas_keep_every_word,), timeout=90)
