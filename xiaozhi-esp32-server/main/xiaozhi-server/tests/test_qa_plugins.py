"""Server plugins that call the Mac sidecars or the web, with every HTTP call faked.

For each: success, upstream error status, timeout, connection refused, empty/garbage body. The
household must always get a short Vietnamese line back (never an exception, never an empty
answer), and a plugin must not hang past its own timeout (the fake records the timeout it was
given).
Run: services/.venv-xiaozhi/bin/python tests/test_qa_plugins.py
"""
import os, sys, json
from types import SimpleNamespace
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import requests
from plugins_func.register import Action

CALLS = []
ROUTES = {}  # url prefix -> callable(method, url, kwargs) -> Response | raises


class Resp:
    def __init__(self, status=200, text="", content=None, js=None):
        self.status_code = status
        self.text = text
        self.content = content if content is not None else text.encode()
        self._js = js

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code}")

    def json(self):
        if self._js is None:
            raise ValueError("no json")
        return self._js


def _request(self, method, url, *a, **k):
    CALLS.append((method.upper(), url, k.get("timeout")))
    for prefix, fn in ROUTES.items():
        if url.startswith(prefix):
            return fn(method, url, k)
    raise requests.exceptions.ConnectionError(f"qa: no route for {url}")


requests.sessions.Session.request = _request

from plugins_func.functions import get_weather as W, get_power_outage as P, get_time as L
from plugins_func.functions import get_meeting_notes as M, web_search as S, get_news_vietnam as N

CONN = SimpleNamespace(config={"plugins": {}})
FAILURES = (
    lambda m, u, k: Resp(500, "boom"),
    lambda m, u, k: Resp(404, ""),
    lambda m, u, k: (_ for _ in ()).throw(requests.exceptions.ReadTimeout("slow")),
    lambda m, u, k: (_ for _ in ()).throw(requests.exceptions.ConnectionError("refused")),
)


def check_sidecar(fn, url_attr, module, ok_text, args=()):
    url = getattr(module, url_attr)
    ROUTES.clear()
    ROUTES[url] = lambda m, u, k: Resp(200, f"  {ok_text}\n")
    r = fn(CONN, *args)
    assert r.action == Action.REQLLM and r.result == ok_text, (fn.__name__, r.result)
    assert all(t is not None and t <= 60 for _, _, t in CALLS[-1:]), f"{fn.__name__}: no/long timeout {CALLS[-1]}"
    for bad in FAILURES:
        ROUTES[url] = bad
        r = fn(CONN, *args)
        assert r.action == Action.REQLLM and r.result and "thử lại" in r.result, (fn.__name__, r.result)
        assert "Traceback" not in r.result and "Error" not in r.result


def test_sidecar_plugins_answer_in_every_failure_mode():
    check_sidecar(W.get_weather, "WEATHER_URL", W, "Hôm nay 30 độ, nắng")
    check_sidecar(P.get_power_outage, "POWER_URL", P, "Không cúp điện hôm nay")
    check_sidecar(L.get_lunar, "LUNAR_URL", L, "Mùng 3 tháng 11")


def test_weather_period_routes_to_forecast_and_unknown_period_to_today():
    ROUTES.clear()
    ROUTES[W.WEATHER_FORECAST_URL] = lambda m, u, k: Resp(200, f"forecast:{k['params']['period']}")
    ROUTES[W.WEATHER_URL] = lambda m, u, k: Resp(200, "today")
    assert W.get_weather(CONN, period="tomorrow").result == "forecast:tomorrow"
    assert W.get_weather(CONN, period="week").result == "forecast:week"
    assert W.get_weather(CONN, period="yesterday").result == "today"
    assert W.get_weather(CONN).result == "today"
    # the prompt builder calls with location=/lang=: must be accepted
    assert W.get_weather(CONN, location="Hà Nội", lang="zh_CN").result == "today"


def test_lunar_passes_the_date_only_when_given():
    ROUTES.clear()
    seen = []
    ROUTES[L.LUNAR_URL] = lambda m, u, k: (seen.append(k["params"]), Resp(200, "x"))[1]
    L.get_lunar(CONN)
    L.get_lunar(CONN, date="2026-12-06")
    assert seen == [{"format": "text"}, {"format": "text", "date": "2026-12-06"}], seen


def test_meeting_notes_strips_citation_line_and_handles_empty():
    ROUTES.clear()
    ROUTES[M.MEETING_NOTES_URL] = lambda m, u, k: Resp(200, '{"citations": {}}\nCâu trả lời đây.')
    assert M.get_meeting_notes(CONN, "hỏi gì đó").result == "Câu trả lời đây."
    ROUTES[M.MEETING_NOTES_URL] = lambda m, u, k: Resp(200, '{"citations": {}}')
    assert "Không tìm thấy" in M.get_meeting_notes(CONN, "q").result
    ROUTES[M.MEETING_NOTES_URL] = lambda m, u, k: Resp(200, "")
    assert M.get_meeting_notes(CONN, "q").result
    for bad in FAILURES:
        ROUTES[M.MEETING_NOTES_URL] = bad
        assert "thử lại" in M.get_meeting_notes(CONN, "q").result


def test_web_search_duckduckgo_sidecar():
    os.environ["SEARCH_BASE_URL"] = "http://127.0.0.1:18999"
    ROUTES.clear()
    ROUTES["http://127.0.0.1:18999/search"] = lambda m, u, k: Resp(200, js={"results": [
        {"title": "Giá vàng", "body": "Vàng 80 triệu", "content": "chi tiết"}, {"title": "rỗng"}, "bad-not-dict"][:2]})
    conn = SimpleNamespace(config={"plugins": {"web_search": {"provider": "duckduckgo", "max_results": 2}}})
    r = S.web_search(conn, "giá vàng")
    assert "Giá vàng" in r.result and "Vàng 80 triệu" in r.result and "rỗng" not in r.result, r.result
    assert ("GET", "http://127.0.0.1:18999/search", 30) in CALLS
    ROUTES["http://127.0.0.1:18999/search"] = lambda m, u, k: Resp(200, js={"results": []})
    assert "không ra thông tin" in S.web_search(conn, "x").result
    ROUTES["http://127.0.0.1:18999/search"] = lambda m, u, k: Resp(200, js=None)  # json() raises
    assert "lỗi" in S.web_search(conn, "x").result
    ROUTES["http://127.0.0.1:18999/search"] = FAILURES[2]
    assert "quá lâu" in S.web_search(conn, "x").result
    ROUTES["http://127.0.0.1:18999/search"] = FAILURES[1]
    assert "lỗi" in S.web_search(conn, "x").result


def test_web_search_input_and_provider_guards():
    conn = SimpleNamespace(config={"plugins": {"web_search": {"provider": "metaso", "api_key": ""}}})
    assert "từ khóa" in S.web_search(conn, None).result and "từ khóa" in S.web_search(conn, "").result
    assert "API key" in S.web_search(conn, "x").result
    conn2 = SimpleNamespace(config={"plugins": {"web_search": {"provider": "bing"}}})
    assert "không hợp lệ" in S.web_search(conn2, "x").result
    conn3 = SimpleNamespace(config={"plugins": {}})  # default provider = the local sidecar
    ROUTES.clear()
    assert "lỗi" in S.web_search(conn3, "x").result  # refused -> a line, not a raise


def _rss(titles, atom=False):
    if atom:
        ents = "".join(f'<entry><title>{t}</title><link rel="alternate" href="http://a/{i}"/>'
                       f"<summary>&lt;b&gt;tóm tắt {i}&lt;/b&gt;</summary></entry>" for i, t in enumerate(titles))
        return f'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">{ents}</feed>'
    items = "".join(f"<item><title>{t}</title><link>http://r/{i}</link><description>mô tả {i}</description></item>"
                    for i, t in enumerate(titles))
    return f'<?xml version="1.0"?><rss><channel>{items}</channel></rss>'


def test_news_vietnam_merges_feeds_and_tolerates_a_dead_one():
    conn = SimpleNamespace(config={"plugins": {"get_news_vietnam": {
        "tech_feeds": ["http://feed.a/rss", "http://feed.b/atom", "http://feed.dead/rss"], "news_count": 4}}})
    ROUTES.clear()
    ROUTES["http://feed.a/rss"] = lambda m, u, k: Resp(200, content=_rss(["A1", "A2", "A3"]).encode())
    ROUTES["http://feed.b/atom"] = lambda m, u, k: Resp(200, content=_rss(["B1", "B2"], atom=True).encode())
    r = N.get_news_vietnam(conn, category="tin công nghệ")
    assert r.action == Action.REQLLM and "1. A1." in r.result and "B1" in r.result, r.result
    assert "<b>" not in r.result, "html in a summary must be stripped"
    assert [x["title"] for x in conn.last_news_vn][:2] == ["A1", "B1"], conn.last_news_vn
    assert len(conn.last_news_vn) == 4


def test_news_vietnam_all_feeds_down_and_garbage_xml():
    conn = SimpleNamespace(config={"plugins": {"get_news_vietnam": {"society_feeds": ["http://feed.x/rss"]}}})
    ROUTES.clear()
    ROUTES["http://feed.x/rss"] = lambda m, u, k: Resp(200, content=b"<html>not xml")
    assert "lấy tin không được" in N.get_news_vietnam(conn).result
    ROUTES["http://feed.x/rss"] = lambda m, u, k: Resp(200, content=_rss(["", "  "]).encode())
    assert "lấy tin không được" in N.get_news_vietnam(conn).result  # only empty titles


def test_news_vietnam_detail_mode():
    conn = SimpleNamespace(config={"plugins": {}})
    assert "Chưa có danh sách" in N.get_news_vietnam(conn, detail=True).result
    conn.last_news_vn = [{"title": "T1", "link": "http://r/1", "description": "mô tả ngắn"}]
    ROUTES.clear()
    page = "<p class='description'>Lead</p><article class='fck_detail'>" + "".join(
        f"<p>Đoạn số {i} khá là dài để vượt ngưỡng nội dung.</p>" for i in range(8)) + "</article>"
    ROUTES["http://r/1"] = lambda m, u, k: Resp(200, content=page.encode())
    r = N.get_news_vietnam(conn, detail=True, index=1)
    assert "Tiêu đề: T1" in r.result and "Đoạn số 3" in r.result, r.result
    # index beyond the list, zero, negative and None fall back to the first article
    for idx in (99, 0, -3, None):
        assert "Tiêu đề: T1" in N.get_news_vietnam(conn, detail=True, index=idx).result, idx
    # a scrape that comes up empty falls back to the feed's description
    ROUTES["http://r/1"] = lambda m, u, k: Resp(200, content=b"<html></html>")
    assert "mô tả ngắn" in N.get_news_vietnam(conn, detail=True).result
    ROUTES["http://r/1"] = FAILURES[3]
    assert "mô tả ngắn" in N.get_news_vietnam(conn, detail=True).result
    conn.last_news_vn = [{"title": "T1", "link": "http://r/1", "description": ""}]
    assert "không lấy được nội dung" in N.get_news_vietnam(conn, detail=True).result


def test_news_category_keys():
    k = N._category_key
    assert k(None) == "society" and k("") == "society"
    assert k("Công nghệ") == "tech" and k("the gioi") == "world" and k("mới nhất") == "latest"
    assert k("xyz") == "society"


def test_youtube_helpers_with_the_adapter_misbehaving():
    from plugins_func.functions import play_youtube as Y
    ROUTES.clear()
    ROUTES[Y.PYTUBE + "/v3/search"] = lambda m, u, k: Resp(200, js={"results": [{"id": "a"}]})
    assert Y._search("bài hát") == [{"id": "a"}]
    ROUTES[Y.PYTUBE + "/v3/search"] = lambda m, u, k: Resp(200, js={"results": None})
    assert Y._search("x") == []
    ROUTES[Y.PYTUBE + "/v3/search"] = lambda m, u, k: Resp(200, js=None)  # body is not JSON
    assert Y._search("x") == []
    ROUTES[Y.PYTUBE + "/v3/search"] = FAILURES[2]
    assert Y._search("x") == []
    assert [Y._parse_dur(x) for x in ("3:45", "1:02:03", "45", "", "abc", None, "1::2")] == [225, 3723, 45, 0, 0, 0, 62]


def test_youtube_download_failure_modes_leave_no_partial_files():
    import tempfile
    from plugins_func.functions import play_youtube as Y
    d = tempfile.mkdtemp(prefix="qa-yt-")
    class Stream(Resp):
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def iter_content(self, chunk_size=0):
            yield b"ID3" + b"\x00" * 100
    vid = "abc123"
    ROUTES.clear()
    ROUTES[Y.PYTUBE + "/v3/video/"] = lambda m, u, k: Resp(200, js={})
    ROUTES[Y.PYTUBE + "/v3/mp3/"] = lambda m, u, k: Resp(404, "")
    assert Y._download(vid, d) is None
    ROUTES[Y.PYTUBE + "/v3/mp3/"] = FAILURES[3]
    assert Y._download(vid, d) is None
    ROUTES[Y.PYTUBE + "/v3/video/"] = lambda m, u, k: Resp(503, js={"bot_check": True})
    try:
        Y._download(vid, d)
        raise AssertionError("a bot check must surface as YouTubeRefused")
    except Y.YouTubeRefused:
        pass
    ROUTES[Y.PYTUBE + "/v3/video/"] = lambda m, u, k: (_ for _ in ()).throw(FAILURES[2](m, u, k))
    ROUTES[Y.PYTUBE + "/v3/mp3/"] = lambda m, u, k: Stream(200)
    got = Y._download(vid, d)
    assert got and os.path.exists(got), got
    leftovers = [f for f in os.listdir(os.path.join(d, "youtube")) if f.endswith(".part")]
    assert leftovers == [], leftovers


def test_keep_newest_keeps_the_playing_songs():
    import tempfile
    from plugins_func.functions import play_youtube as Y
    d = tempfile.mkdtemp(prefix="qa-yt-")
    for i in range(6):
        p = os.path.join(d, f"{i}.mp3")
        open(p, "wb").write(b"x")
        os.utime(p, (1000 + i, 1000 + i))
    open(os.path.join(d, "note.txt"), "w").write("keep me")
    Y._keep_newest(d, keep=2)
    assert sorted(f for f in os.listdir(d)) == ["4.mp3", "5.mp3", "note.txt"]
    Y._keep_newest(os.path.join(d, "missing"), keep=1)  # a folder that does not exist is not an error


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
