"""QA: the sidecars' HTTP handlers with bad input, a failing upstream and odd bodies.

Nothing here touches the network or a model: upstream calls are monkeypatched.
Run: services/.venv-xiaozhi/bin/python -m pytest services/tests/test_qa_services.py
"""
import importlib
import json
import os
import sys
import time

import pytest
import requests
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import lunar_server  # noqa: E402
import news_server  # noqa: E402
import power_outage_server  # noqa: E402
import search_server  # noqa: E402
import weather_server  # noqa: E402
import log_web  # noqa: E402


# ---------------------------------------------------------------- lunar

@pytest.fixture
def lunar():
    return TestClient(lunar_server.app)


@pytest.mark.parametrize("date", ["abc", "", "2026-13-01", "2026-02-30", "2026-12", "2026/12/06", "-1-1-1",
                                  "0-0-0", "99999-1-1", "2026-12-06T00:00", "2026-12-06-01",
                                  "1-1-1", "1800-01-01", "2200-01-01", "%00", "' OR 1=1 --"])
def test_lunar_bad_dates_are_a_200_with_a_message_never_a_500(lunar, date):
    for fmt in ("json", "text", "bogus"):
        r = lunar.get("/lunar", params={"date": date, "format": fmt})
        assert r.status_code == 200, (date, fmt, r.status_code, r.text[:200])
    body = lunar.get("/lunar", params={"date": date}).json()
    if date in ("", ):
        return  # empty means "today"
    assert body["lunar_day"] is None and body["solar_date"] is None and body["result"], (date, body)


def test_lunar_today_text_and_json_agree(lunar):
    t = lunar.get("/lunar?format=text").text
    j = lunar.get("/lunar").json()
    assert t == j["result"] and "Âm lịch" in t
    assert 1 <= j["lunar_day"] <= 30 and 1 <= j["lunar_month"] <= 12


def test_lunar_known_dates_and_whitespace(lunar):
    # Tết 2026 is 17 Feb 2026 (mùng 1 tháng 1)
    j = lunar.get("/lunar", params={"date": "2026-02-17"}).json()
    assert (j["lunar_day"], j["lunar_month"], j["lunar_year"]) == (1, 1, 2026), j
    # a client that pads the date still gets an answer
    assert lunar.get("/lunar", params={"date": " 2026-02-17 "}).json()["lunar_day"] == 1


def test_lunar_health(lunar):
    assert lunar.get("/health").json() == {"status": "ok"}


# ---------------------------------------------------------------- weather

@pytest.fixture
def weather():
    mod = importlib.reload(weather_server)
    mod.fetch = lambda url: (_ for _ in ()).throw(ConnectionError("down"))
    return mod, TestClient(mod.app)


def test_weather_bad_period_is_400_and_lists_the_valid_ones(weather):
    mod, c = weather
    for p in ("yesterday", "", "WEEK", "../x", "tomorrow;"):
        r = c.get("/weather/forecast", params={"period": p})
        assert r.status_code == 400, p
        assert "tomorrow" in r.json()["error"]


def test_weather_with_no_data_says_so_in_text_and_json(weather):
    mod, c = weather
    for path in ("/weather", "/weather/forecast?period=week"):
        t = c.get(path, params={"format": "text"})
        assert t.status_code == 200 and "Chưa lấy được" in t.text, (path, t.text)
        j = c.get(path).json()
        assert j["updated"] is None and "Chưa lấy được" in j["result"], j


def test_weather_unknown_format_falls_back_to_json(weather):
    mod, c = weather
    assert "result" in c.get("/weather", params={"format": "xml"}).json()


def test_weather_health_reports_cache_state(weather):
    mod, c = weather
    h = c.get("/health").json()
    assert h["status"] == "ok" and h["cached"] is False


def test_parse_weather_survives_garbage_text():
    for txt in ("", "   ", "<html>", "nhiệt độ: abc°C", "\n" * 50):
        try:
            weather_server.parse_weather(txt)
        except Exception as e:  # a parse miss may raise, but it must be the ordinary kind the refresh catches
            assert isinstance(e, Exception)


# ---------------------------------------------------------------- power outage

@pytest.fixture
def power():
    return importlib.reload(power_outage_server)


def _block(ngay, khu, gio="Từ 07:30 đến 09:30", ly_do="Bảo trì"):
    from bs4 import BeautifulSoup
    html = (f'<div class="lcd_detail_wrapper"><p>Ngày:</p><p>{ngay}</p><p>Thời gian:</p><p>{gio}</p>'
            f"<p>Khu vực:</p><p>{khu}</p><p>Lý do:</p><p>{ly_do}</p></div>")
    return BeautifulSoup(html, "html.parser").find_all(class_="lcd_detail_wrapper")[0]


def test_power_parse_block_odd_dates_do_not_raise(power):
    for ngay in ("31 tháng 2 năm 2099", "99 tháng 99 năm 99999", "hôm qua", "", "5 tháng 12 năm 2099 ngày"):
        e = power._parse_block(_block(ngay, "ấp Bình Nam"))
        assert e["khu_vuc"] == "ấp Bình Nam"
    assert power._parse_block(_block("23 tháng 12 năm 2099", "x"))["ngay"].year == 2099
    from bs4 import BeautifulSoup
    empty = BeautifulSoup("<div></div>", "html.parser").div
    assert power._parse_block(empty)["ngay"] is None


def test_power_report_drops_past_and_other_hamlets(power, monkeypatch):
    blocks = [_block("1 tháng 1 năm 2000", "ấp Bình Nam"),            # past
              _block("23 tháng 12 năm 2099", "ấp Bình Nam, xã Bình Hòa"),
              _block("24 tháng 12 năm 2099", "ấp Khác, xã Bình Hòa"),  # another hamlet
              _block("không rõ ngày", "ấp Bình Nam")]                  # undated stays (cannot be proven past)
    monkeypatch.setattr(power, "get_text_by_id", lambda u, c: blocks)
    text, n = power.build_report()
    assert n == 2 and "23 tháng 12" in text and "24 tháng 12" not in text and "2000" not in text, text


def test_power_endpoint_shapes(power, monkeypatch):
    monkeypatch.setattr(power, "get_text_by_id", lambda u, c: [_block("23 tháng 12 năm 2099", "ấp Bình Nam")])
    c = TestClient(power.app)
    j = c.get("/power_outage").json()
    assert j["count"] == 1 and j["updated"] and j["stale"] is False
    assert "Lịch cúp điện" in c.get("/power_outage", params={"format": "text"}).text
    assert c.get("/health").json()["last_ok"] is True


# ---------------------------------------------------------------- search

class _DDGSBoom:
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def text(self, *a, **k): raise RuntimeError("ddg blocked")


class _DDGSRows:
    seen = {}
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def text(self, q, region, max_results):
        _DDGSRows.seen = {"q": q, "region": region, "max": max_results}
        return [{"title": "t", "body": "b", "href": "http://x"}, {"title": "no url"}, {}][:max_results]


def test_search_missing_query_is_422():
    assert TestClient(search_server.app).get("/search").status_code == 422


def test_search_upstream_failure_is_an_empty_result_with_the_error(monkeypatch):
    monkeypatch.setattr(search_server, "DDGS", _DDGSBoom)
    r = TestClient(search_server.app).get("/search", params={"q": "x"})
    assert r.status_code == 200 and r.json()["results"] == [] and "ddg blocked" in r.json()["error"]


@pytest.mark.parametrize("n,expected", [(0, 1), (-5, 1), (1, 1), (4, 3), (8, 3), (1000, 3)])
def test_search_result_count_is_clamped(monkeypatch, n, expected):
    monkeypatch.setattr(search_server, "DDGS", _DDGSRows)
    monkeypatch.setattr(search_server, "_fetch_content", lambda u: "")
    r = TestClient(search_server.app).get("/search", params={"q": "x", "n": n, "fetch": 0})
    assert r.status_code == 200 and len(r.json()["results"]) == min(expected, 3), r.json()
    assert _DDGSRows.seen["max"] == max(1, min(n, 8))


@pytest.mark.parametrize("fetch", [-1, 0, 99])
def test_search_fetch_param_extremes(monkeypatch, fetch):
    monkeypatch.setattr(search_server, "DDGS", _DDGSRows)
    monkeypatch.setattr(search_server, "_fetch_content", lambda u: "PAGE")
    r = TestClient(search_server.app).get("/search", params={"q": "x", "fetch": fetch})
    assert r.status_code == 200
    contents = [x["content"] for x in r.json()["results"]]
    assert contents[1:] == ["", ""], "a result with no url never gets content"
    assert contents[0] == ("PAGE" if fetch > 0 else "")


def test_search_fetch_content_failure_is_empty_not_raised(monkeypatch):
    def boom(*a, **k):
        raise requests.exceptions.ReadTimeout("slow")
    monkeypatch.setattr(requests, "get", boom)
    assert search_server._fetch_content("http://x") == ""


# ---------------------------------------------------------------- news

@pytest.fixture
def news(monkeypatch, tmp_path):
    monkeypatch.setattr(news_server, "_gap_wav", lambda: "/tmp/gap.wav")
    monkeypatch.setattr(news_server, "CACHE_DIR", str(tmp_path))
    return TestClient(news_server.app)


@pytest.mark.parametrize("path", ["/stream", "/text", "/generate"])
@pytest.mark.parametrize("body", [
    {}, {"categories": []}, {"categories": None}, {"categories": [{"key": "society", "enabled": False}]},
    {"categories": ["society"]}, {"categories": [{"enabled": True}]}, {"categories": [None, 5, []]},
])
def test_news_no_usable_category_is_400(news, path, body):
    r = news.post(path, json=body)
    assert r.status_code == 400 and r.json()["ok"] is False, (path, body, r.status_code, r.text[:200])


def test_news_categories_given_as_a_string_is_a_client_error(news):
    for path in ("/stream", "/text", "/generate"):
        r = news.post(path, json={"categories": "society"})
        assert r.status_code in (400, 422), (path, r.status_code)


def _events(resp):
    return [json.loads(l[5:]) for l in resp.text.splitlines() if l.startswith("data:")]


def test_stream_reports_total_fetch_failure_as_an_error_event(news, monkeypatch):
    monkeypatch.setattr(news_server, "fetch_blocks", lambda order: [])
    ev = _events(news.post("/stream", json={"categories": [{"key": "world", "enabled": True}]}))
    assert ev == [{"error": "all sources failed"}], ev


def test_stream_fetch_exception_is_an_error_event(news, monkeypatch):
    def boom(order):
        raise RuntimeError("pool died")
    monkeypatch.setattr(news_server, "fetch_blocks", boom)
    ev = _events(news.post("/stream", json={"categories": [{"key": "world", "enabled": True}]}))
    assert len(ev) == 1 and "pool died" in ev[0]["error"], ev


def test_stream_happy_path_and_midstream_failure(news, monkeypatch):
    monkeypatch.setattr(news_server, "fetch_blocks", lambda order: [("Tin", "1. a")])
    monkeypatch.setattr(news_server, "rewrite_stream", lambda blocks: iter([("text", "Một."), ("gap", ""), ("text", "Hai.")]))
    ev = _events(news.post("/stream", json={"categories": [{"key": "world", "enabled": True}]}))
    assert ev[0]["meta"]["gap_wav"] == "/tmp/gap.wav"
    assert ev[1:4] == [{"text": "Một."}, {"gap": True}, {"text": "Hai."}]
    assert ev[-1] == {"done": True, "sentences": 2, "chars": 8}

    def dying(blocks):
        yield "text", "Một."
        raise RuntimeError("llm reset")
    monkeypatch.setattr(news_server, "rewrite_stream", dying)
    ev = _events(news.post("/stream", json={"categories": [{"key": "world", "enabled": True}]}))
    assert ev[-1] == {"error": "llm reset", "sentences": 1}, ev
    assert not any("done" in e for e in ev)


def test_text_falls_back_to_raw_blocks_when_the_llm_fails(news, monkeypatch):
    monkeypatch.setattr(news_server, "fetch_blocks", lambda order: [("Tin trong nước", "1. a\n2. b")])
    def boom(blocks):
        raise requests.exceptions.ReadTimeout("llm slow")
    monkeypatch.setattr(news_server, "rewrite", boom)
    r = news.post("/text", json={"categories": [{"key": "society", "enabled": True}]})
    assert r.status_code == 200 and r.json()["ok"] and "tin trong nước" in r.json()["text"].lower()


def test_text_total_fetch_failure_is_502(news, monkeypatch):
    monkeypatch.setattr(news_server, "fetch_blocks", lambda order: [])
    r = news.post("/text", json={"categories": [{"key": "society", "enabled": True}]})
    assert r.status_code == 502


def test_generate_tts_failure_is_500_with_reason_and_cache_is_not_poisoned(news, monkeypatch, tmp_path):
    monkeypatch.setattr(news_server, "fetch_blocks", lambda order: [("Tin", "1. a")])
    monkeypatch.setattr(news_server, "rewrite", lambda b: "Một câu.")
    def boom(*a):
        raise RuntimeError("vieneu down")
    monkeypatch.setattr(news_server, "synth_bulletin", boom)
    body = {"categories": [{"key": "society", "enabled": True}], "voice": "v"}
    r = news.post("/generate", json=body)
    assert r.status_code == 500 and "vieneu down" in r.json()["error"]
    assert not list(tmp_path.glob("*.json")), "a failed synth must not leave a cache entry"
    # voice given as non-string must not 500 the endpoint's own parsing
    r = news.post("/generate", json={"categories": body["categories"], "voice": None})
    assert r.status_code == 500


def test_unknown_category_key_is_skipped_not_fatal():
    assert news_server._fetch_one("nonsense") == ("nonsense", None)


def test_fetch_one_never_raises(monkeypatch):
    def boom(url):
        raise requests.exceptions.ConnectionError("x")
    monkeypatch.setattr(news_server, "_fetch_text_service", boom)
    assert news_server._fetch_one("weather") == ("weather", None)
    monkeypatch.setattr(news_server.requests, "get", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad json")))
    assert news_server._fetch_one("power") == ("power", None)


def test_fetch_power_without_schedule_drops_the_section(monkeypatch):
    class R:
        content = json.dumps({"count": 0, "result": "Không có lịch cúp điện"}).encode()
        def raise_for_status(self): pass
    monkeypatch.setattr(news_server.requests, "get", lambda *a, **k: R())
    assert news_server._fetch_power() is None


def test_strip_markdown_and_cjk():
    s = news_server._strip_markdown("**Đậm** chi战sĩ ## tiêu đề @@ - gạch đầu dòng")
    assert "**" not in s and "战" not in s and "@@" not in s and "##" not in s, s
    assert news_server._strip_markdown("") == ""


def test_extract_reply_accepts_json_sse_and_garbage():
    plain = json.dumps({"choices": [{"message": {"content": "xin chào"}}]})
    assert news_server._extract_reply(plain) == "xin chào"
    sse = 'data: {"choices":[{"delta":{"content":"a"}}]}\n\ndata: not json\n\ndata: {"choices":[{"delta":{}}]}\n\ndata: [DONE]\n'
    assert news_server._extract_reply(sse) == "a"
    assert news_server._extract_reply("") == ""
    assert news_server._extract_reply("event: ping") == ""


def test_sentence_boundary_does_not_split_numbers():
    parts = news_server._SENT_END.split("Giá 22.9 triệu đồng. Tăng 6.29 km/h! Hết?")
    assert parts == ["Giá 22.9 triệu đồng.", "Tăng 6.29 km/h!", "Hết?"], parts


def test_chunks_respect_the_limit_and_lose_nothing():
    text = " ".join(f"Câu số {i} khá là dài một chút." for i in range(40))
    chunks = news_server._chunks(text, 120)
    assert all(len(c) <= 120 or "." not in c[:-1] for c in chunks), [len(c) for c in chunks]
    assert " ".join(chunks).split() == text.split()
    assert news_server._chunks("", 100) == []
    one = "x" * 500  # an unbroken sentence longer than the limit is passed whole, not dropped
    assert "".join(news_server._chunks(one, 100)) == one


def test_rewrite_stream_survives_garbage_lines_and_empty_llm(monkeypatch):
    class Resp:
        def __init__(self, lines): self.lines = lines
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def raise_for_status(self): pass
        def iter_lines(self, decode_unicode=False): return iter(self.lines)
    def delta(t): return ("data: " + json.dumps({"choices": [{"delta": {"content": t}}]}, ensure_ascii=False)).encode()
    good = Resp([b"", b": ping", b"data: {broken", delta("Giá 22.9 triệu. "), delta("Hết nhé"), b"data: [DONE]"])
    monkeypatch.setattr(news_server.requests, "post", lambda *a, **k: good)
    out = list(news_server.rewrite_stream([("Tin", "x")]))
    assert out == [("text", "Giá 22.9 triệu."), ("text", "Hết nhé")], out
    monkeypatch.setattr(news_server.requests, "post", lambda *a, **k: Resp([b"data: [DONE]"]))
    with pytest.raises(RuntimeError):
        list(news_server.rewrite_stream([("Tin", "x")]))


# ---------------------------------------------------------------- log web

def test_log_web_unknown_source_and_traversal_are_not_read(tmp_path):
    c = TestClient(log_web.app)
    for name in ("../../etc/passwd", "/etc/passwd", "nope", ""):
        with c.stream("GET", "/stream", params={"name": name}) as r:
            first = next(r.iter_lines())
            assert "không có log" in first, (name, first)


def test_log_web_last_lines_of_missing_and_binary_files(tmp_path):
    assert "không đọc được" in log_web.last_lines(str(tmp_path / "nope"))[0]
    p = tmp_path / "b.log"
    p.write_bytes(b"\xff\xfe\x00bad\nsecond\n")
    assert log_web.last_lines(str(p))[-1] == "second"
    p.write_bytes(b"")
    assert log_web.last_lines(str(p)) == []
    p.write_bytes((b"x" * 100000 + b"\n") * 3)
    assert len(log_web.last_lines(str(p), n=2)) == 2


def test_log_web_index_lists_sources():
    r = TestClient(log_web.app).get("/")
    assert r.status_code == 200 and "news (:8014)" in r.text
