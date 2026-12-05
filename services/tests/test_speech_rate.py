"""speech_rate: a transcript longer than the voice under it is rejected; real commands are not.

Cases are real R1 clips from services/asr_debug (2026-12-04), voiced seconds measured by Silero.

Run: services/.venv-xiaozhi/bin/python -m pytest services/tests/test_speech_rate.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from speech_rate import too_fast  # noqa: E402


def test_the_hallucinated_sentence_over_a_cut_off_question_is_rejected():
    assert too_fast("những bài văn nghị luận văn học về đêm tết.", 0.51)


def test_real_commands_pass():
    assert not too_fast("a lô a lô đồng nghiệp.", 1.02)
    assert not too_fast("thời tiết ngày mai như thế nào.", 1.37)
    assert not too_fast("tắt đèn giùm tao.", 1.60)


def test_a_two_word_command_over_a_sliver_of_voice_passes():
    assert not too_fast("tắt đèn", 0.15)


def test_unmeasured_voice_never_rejects():
    assert not too_fast("những bài văn nghị luận văn học về đêm tết.", math.inf)
