"""Text on its way to the synth: sentence splitting, markdown/emoji cleaning, edge trimming.

What the household hears depends on these: "25.5 độ" must not become "25" + "5 độ", a markdown
reply must not read its asterisks, a VieNeu emotion cue must keep its brackets.
Run: services/.venv-xiaozhi/bin/python tests/test_qa_tts_text.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qa_harness import *  # noqa
from core.utils.tts import MarkdownCleaner
from core.utils import textUtils


def feed(chunks, stop=True):
    """Stream chunks into a fresh TTS buffer the way the text thread does; return the segments."""
    t = FakeTTS({"output_dir": "/tmp"}, True)
    t.is_first_sentence = True
    out = []
    for c in chunks:
        t.tts_text_buff.append(c)
        s = t._get_segment_text()
        while s:
            out.append(s)
            s = t._get_segment_text()
    if stop:
        t.tts_stop_request = True
        s = t._get_segment_text()
        while s:
            out.append(s)
            s = t._get_segment_text()
    return out


def test_decimal_numbers_are_not_sentence_ends():
    out = feed(["Hôm nay 25.5 độ, mai 3.", "5 độ. Hết rồi."])
    joined = " ".join(out)
    assert "25.5" in joined and "3.5" in joined, out
    assert not any(s.endswith("25") for s in out), out


def test_chunks_arriving_one_char_at_a_time():
    text = "Chào mày. Hôm nay trời đẹp lắm. Đi chơi không?"
    out = feed(list(text))
    assert "".join(out).replace(" ", "") == "Chàomày" + "Hômnaytrờiđẹplắm" + "Đichơikhông?", out
    assert len(out) >= 3, out
    assert out[0].startswith("Chào mày"), out


def test_long_sentence_without_punctuation_is_cut_softly():
    words = " ".join(["từ"] * 120)
    out = feed([words])
    assert len(out) >= 2 and all(len(s) <= 90 for s in out), [len(s) for s in out]


def test_no_text_lost_or_repeated_on_stop():
    out = feed(["một hai ba bốn năm"])  # no terminator at all
    assert out == ["một hai ba bốn năm"], out
    assert feed([""]) == []


def test_emotion_cue_keeps_brackets_at_chunk_edge():
    out = feed(["Ừ được rồi. [cười]"])
    assert any("[cười]" in s for s in out), out


def test_markdown_is_stripped():
    c = MarkdownCleaner.clean_markdown
    assert c("**đậm** và *nghiêng* và `code`") .replace("`", "") == "đậm và nghiêng và code"
    assert c("# Tiêu đề\nnội dung").startswith("Tiêu đề")
    assert c("[link](http://x.y/z) ở đây") == "link ở đây"
    assert "```" not in c("trước\n```py\nprint(1)\n```\nsau")
    assert "print" not in c("trước\n```py\nprint(1)\n```\nsau")
    assert c("- một").startswith("- một")
    assert "😀" not in c("vui 😀 quá")


def test_markdown_cleaner_never_returns_none_or_crashes_on_odd_input():
    for s in ("", " ", "\n\n", "|", "| a |", "$$", "$", "**", "```", "[](", "\\", "_" * 50, "*" * 50,
              "a" * 20000, "| a | b |\n|---|---|\n| 1 | 2 |"):
        r = MarkdownCleaner.clean_markdown(s)
        assert isinstance(r, str), (s, r)


def test_edge_trimming():
    f = textUtils.get_string_no_punctuation_or_emoji
    assert f("  Xin chào!  ") == "Xin chào"
    assert f("...~") == ""
    assert f("[cười]") == "[cười]"  # brackets belong to the cue
    assert f("😀 ok 😀") == "ok"
    assert f("") == ""


def test_check_emoji_strips_emoji_and_turns_newlines_into_spaces():
    assert textUtils.check_emoji("a\nb 😀") == "a b "


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
