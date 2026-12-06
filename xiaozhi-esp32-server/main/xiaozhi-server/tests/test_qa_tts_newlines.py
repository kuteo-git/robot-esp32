"""Line breaks and intraword `_`/`*` survive the markdown clean before the synth (QA Q6).

check_emoji, the last step of MarkdownCleaner.clean_markdown, deleted every "\\n" instead of
turning it into a space: "# Tiêu đề\\nnội dung" -> "Tiêu đềnội dung", "- một\\n- hai" -> "- một- hai".
The emphasis rules also ate `_`/`*` inside words: "snake_case_name" -> "snakecasename".

Run: services/.venv-xiaozhi/bin/python tests/test_qa_tts_newlines.py
"""
import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from core.utils.tts import MarkdownCleaner

c = MarkdownCleaner.clean_markdown


def words(s):
    return re.findall(r"\w+", s)


def test_a_line_break_is_a_word_break():
    assert words(c("# Tiêu đề\nnội dung")) == ["Tiêu", "đề", "nội", "dung"], c("# Tiêu đề\nnội dung")
    assert words(c("Có hai món:\n- táo\n- cam")) == ["Có", "hai", "món", "táo", "cam"], c("Có hai món:\n- táo\n- cam")
    assert words(c("một\n\nhai\r\nba")) == ["một", "hai", "ba"], c("một\n\nhai\r\nba")


def test_identifiers_inside_words_are_kept():
    for t in ("snake_case_name", "2*3*4", "file_name.txt"):
        assert c(t) == t, (t, c(t))


def test_emphasis_is_still_removed():
    assert c("**đậm** và *nghiêng* với _gạch_") == "đậm và nghiêng với gạch"
    assert c("**Giá:** 5k") == "Giá: 5k"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
