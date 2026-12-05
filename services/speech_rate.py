"""Words per second of voice: the check that catches a transcript longer than the speech under it.

A model given a clip that is mostly noise around a fragment of speech can return a fluent sentence
far too long for the voice in it (2026-12-04: the tail "thế nào" of a cut-off question, 0.51s of
voice, came back from PhoWhisper as the 10-word "những bài văn nghị luận văn học về đêm tết.").
Measured on the 43 R1 clips in asr_debug that day: real commands top out at 5.9 words per voiced
second, the hallucinations sit at 18-28. SLACK keeps a two-word command over a sliver of voice.
"""
import math
import os
import re

MAX_WORDS_PER_VOICED_SECOND = float(os.environ.get("STT_MAX_WPS", "8"))
SLACK_WORDS = 1


def too_fast(text: str, voiced_seconds: float) -> bool:
    """True when `text` has more words than `voiced_seconds` of speech could carry.
    `voiced_seconds` is math.inf when the voice could not be measured, which never rejects."""
    if math.isinf(voiced_seconds):
        return False
    words = len(re.findall(r"\w+", text))
    return words > MAX_WORDS_PER_VOICED_SECOND * voiced_seconds + SLACK_WORDS
