"""F3: a markdown table in an answer is read aloud in Vietnamese, not in Chinese.

MarkdownCleaner._replace_table_block (core/utils/tts.py) rewrites a table into the lines
"表头是：", "第 N 行：", "单行表格：" and hands them to the speech synthesiser. The household
speaks Vietnamese; the synth is sent Chinese words around the cells. (The follow-up pass
translated "every Chinese string that can reach the LLM" but not this one, which reaches the TTS.)

Run from the xiaozhi-server dir: python tests/qa_failing/f3_table_is_read_in_chinese.py
Exits non-zero while the bug exists.
"""
import os, re, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from qa_harness import *  # noqa

HAN = re.compile(r"[一-鿿]")


async def table_reply():
    reply = "Đây nè:\n\n| Món | Giá |\n|---|---|\n| Phở | 50 |\n| Bún | 40 |\n\nXong."
    llm = FakeLLM(lambda u, n, d: reply)
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        await dev.say("cho xem bảng giá")
        await dev.until_tts_stop()
        han = [t for t in FakeTTS.spoken if HAN.search(t)]
        assert not han, f"the synth was asked to speak Chinese: {han}"
        await dev.close()


if __name__ == "__main__":
    run_all((table_reply,))
