"""Q-direct: the streamed `direct_answer` reply is corrupted before it reaches the synth.

The LLM answers plain chat through the virtual `direct_answer` tool; chat() cuts the growing
`response` argument into slices (everything but the last 5 chars) and queues each slice for TTS.

Expected: the words spoken equal the words the LLM wrote, whatever size the provider's deltas are.
Actual, two defects:
 1. Each slice goes through _clean_response_garbage, whose last line is
    `re.sub(r'["\\'}\\]]+$', '', result.rstrip()).rstrip()`: a slice that happens to end on a space
    loses it, so the next slice is glued on ("mày," + "hôm" -> "mày,hôm", "lắm"+"nha" -> "lắmnha"),
    and a slice ending on `"`, `'` or `]` loses it ("[cười]" -> "[cười", `"ok"` -> `ok`). With
    BPE-style deltas this hits roughly one word in five.
 2. A provider that streams the arguments with \\uXXXX escapes (ensure_ascii JSON): the partial
    parse in _extract_direct_answer_response only unescapes \\" \\n \\\\, so the speaker reads
    "Ch\\u00e0o m\\u00e0y" and the final flush slices the fully parsed text at an offset measured on
    the unparsed one.

Code: core/connection.py chat() direct_answer block, _clean_response_garbage,
_extract_direct_answer_response.

Run: services/.venv-xiaozhi/bin/python tests/qa_failing/test_direct_answer_stream_text.py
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


async def main():
    bad = []
    for n in (3, 5, 7, 11):
        got = await spoken_for(n, False)
        if words(got) != words(TEXT):
            bad.append((f"utf8 deltas of {n}", got))
    for n in (4, 9):
        got = await spoken_for(n, True)
        if words(got) != words(TEXT):
            bad.append((f"\\u-escaped deltas of {n}", got))
    assert not bad, "spoken text differs from what the LLM wrote:\n" + "\n".join(f"  {k}: {v}" for k, v in bad)

if __name__ == "__main__":
    run(main(), timeout=90)
    print("ok")
