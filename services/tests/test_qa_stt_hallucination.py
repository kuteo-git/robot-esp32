"""The STT outro filter drops invented YouTube outros, not ordinary speech (QA Q8).

The speech model invents closing lines on silence or noise, mostly YouTube outros, and
_looks_like_hallucination blanks them. Bare markers such as "hẹn gặp lại", "phụ đề", "cho kênh"
and "theo dõi và" also blanked "tạm biệt, hẹn gặp lại nha" or "mở phụ đề lên", and the R1 never
answered.

stt_server cannot be imported here (it loads the ChunkFormer model at import), so the function and
the marker list are extracted from the source with ast.
"""
import ast
import os

import pytest

SRC = os.path.join(os.path.dirname(__file__), "..", "stt_server.py")


def _load():
    tree = ast.parse(open(SRC, encoding="utf-8").read())
    keep = [n for n in tree.body
            if (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in ("HALLUCINATION_MARKERS", "OUTRO_WORDS") for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name == "_looks_like_hallucination")]
    ns = {}
    exec(compile(ast.Module(keep, []), SRC, "exec"), ns)
    return ns["_looks_like_hallucination"]


looks_like_hallucination = _load()


@pytest.mark.parametrize("said", [
    "hẹn gặp lại nhé",
    "Tạm biệt, hẹn gặp lại.",
    "tạm biệt hẹn gặp lại nha",
    "mở phụ đề lên",
    "chuyển cho kênh tin tức",
    "bật nhạc rồi theo dõi và báo tao",
    "bấm chuông cửa",
    "phát video tiếp theo",
    "cảm ơn nha",
    "theo dõi thời tiết giúp tao",
    "đăng ký kênh Sơn Tùng giúp tao",
    "subscribe kênh này đi",
    "mở mấy kênh tao đã subscribe",
    "đăng kí kênh VTV24 cho tao",
])
def test_ordinary_speech_is_kept(said):
    assert not looks_like_hallucination(said), said


@pytest.mark.parametrize("outro", [
    "Hẹn gặp lại các bạn trong những video tiếp theo",
    "Hãy đăng ký kênh để ủng hộ mình nhé",
    "Cảm ơn các bạn đã theo dõi",
    "Cảm ơn các bạn, đã xem video!",
    "Phụ đề bởi cộng đồng Amara.org",
    "Phụ đề được thực hiện bởi Ghiền Mì Gõ",
    "Hãy subscribe cho kênh Ghiền Mì Gõ để không bỏ lỡ những video hấp dẫn",
    "cảm ơn các bạn đã xem video và hẹn gặp lại các bạn",
    "Nhớ subscribe để ủng hộ kênh nha",
    "Đăng ký kênh để không bỏ lỡ video mới",
    "Thanks for watching!",
    "",
    "...",
    "ừ ừ ừ ừ",
])
def test_outros_and_empty_are_dropped(outro):
    assert looks_like_hallucination(outro), outro
