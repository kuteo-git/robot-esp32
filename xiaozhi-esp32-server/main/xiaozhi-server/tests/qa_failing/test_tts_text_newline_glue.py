"""Q-newline: line breaks in a reply glue the words on either side together before the synth.

Expected: "Có hai món:\n- táo\n- cam" is spoken as separate words ("táo", "cam"), and
"snake_case_name" / "2*3*4" are not mangled by the markdown rules.
Actual: MarkdownCleaner.clean_markdown ends with check_emoji(), which DELETES every "\n"
(it does not replace it with a space): "# Tiêu đề\nnội dung" -> "Tiêu đềnội dung",
"- một\n- hai" -> "- một- hai" (VieNeu reads "một- hai" as one token). The italic rule also eats
underscores/asterisks inside words ("snake_case_name" -> "snakecasename", "2*3*4" -> "234").
An LLM that answers with a short list does this; the persona prompt asks for plain speech, so
it is rare, but one list read as "táo- cam" is what the household hears.

Run: services/.venv-xiaozhi/bin/python tests/qa_failing/test_tts_text_newline_glue.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qa_harness import *  # noqa
from core.utils.tts import MarkdownCleaner

c = MarkdownCleaner.clean_markdown
bad = []
if "Tiêu đề nội" not in c("# Tiêu đề\nnội dung").replace("  ", " "):
    bad.append(("heading newline", c("# Tiêu đề\nnội dung")))
if "một hai" not in c("- một\n- hai").replace("- ", "").replace("-", ""):
    bad.append(("list newline", c("- một\n- hai")))
if "snake_case_name" not in c("snake_case_name"):
    bad.append(("underscores", c("snake_case_name")))
assert not bad, bad
print("ok")
