"""Q-stthall: ordinary spoken phrases are dropped as "YouTube outro hallucinations".

Expected: only transcripts that are an outro (e.g. "cảm ơn các bạn đã xem video") are blanked; a
household goodbye ("tạm biệt, hẹn gặp lại nha") or a command containing "phụ đề" / "cho kênh"
is passed to the speaker's LLM.
Actual: _looks_like_hallucination does a plain substring test against HALLUCINATION_MARKERS,
which contains bare "hẹn gặp lại", "cho kênh", "theo dõi và", "phụ đề". The server returns
{"text": ""} and the R1 never answers.

stt_server cannot be imported here (it loads the ChunkFormer model at import), so the function and
the marker list are extracted from the source with ast.

Run: services/.venv-xiaozhi/bin/python -m pytest services/tests/qa_failing/test_stt_hallucination_markers.py
"""
import ast
import os

import pytest

SRC = os.path.join(os.path.dirname(__file__), "..", "..", "stt_server.py")


def _load():
    tree = ast.parse(open(SRC, encoding="utf-8").read())
    keep = [n for n in tree.body
            if (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "HALLUCINATION_MARKERS" for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name == "_looks_like_hallucination")]
    ns = {}
    exec(compile(ast.Module(keep, []), SRC, "exec"), ns)
    return ns["_looks_like_hallucination"]


@pytest.mark.parametrize("said", [
    "tạm biệt hẹn gặp lại nha",
    "mở phụ đề lên",
    "chuyển cho kênh tin tức",
    "bật nhạc rồi theo dõi và báo tao",
])
def test_ordinary_speech_is_not_an_outro(said):
    assert not _load()(said), said


def test_real_outro_is_still_caught():
    f = _load()
    assert f("cảm ơn các bạn đã xem video và hẹn gặp lại các bạn")
    assert f("hãy subscribe cho kênh ghiền mì gõ")
