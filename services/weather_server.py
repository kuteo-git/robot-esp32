"""
weather_server — weather for Binh Hoa Trung (Moc Hoa, Long An), scraped from thoitiet.vn.
Parsed with PLAIN CODE (no AI). Serves both the xiaozhi robot (get_weather plugin) AND Home Assistant.

- GET /weather        -> JSON {"result": "<forecast text>", "location", "updated", "stale"}
- GET /weather?format=text -> returns plain text directly (for HA template/TTS)
- GET /health
In-RAM cache, auto-refreshes in the background every REFRESH_SEC. Public on 0.0.0.0:8010.
Log: stdout (view via the bundled log viewer, services/log_web.py, port 8009).
"""
import os
import re
import time
import threading
from datetime import datetime

import requests
from bs4 import BeautifulSoup
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
import uvicorn

from _logsetup import make_logger, install_request_logging

URL = os.environ.get("WEATHER_URL", "https://thoitiet.vn/long-an/moc-hoa/binh-hoa-trung")
CLASS = os.environ.get("WEATHER_CLASS", "col-12 col-md-8")
LOCATION = os.environ.get("WEATHER_LOCATION", "Bình Hòa Trung, Mộc Hóa, Long An")
PORT = int(os.environ.get("WEATHER_PORT", "8010"))
REFRESH_SEC = int(os.environ.get("WEATHER_REFRESH_SEC", "1200"))  # 20 minutes
HOURS = int(os.environ.get("WEATHER_HOURS", "10"))  # number of hourly slots to return
RETRY_SEC = int(os.environ.get("WEATHER_RETRY_SEC", "300"))  # after a failed refresh

# /weather (above) is TODAY only -- thoitiet.vn has separate pages for "tomorrow" and "the coming
# week", both under the same div class. Cached and refreshed separately since day-level data doesn't
# change minute to minute the way today's hourly data does.
TOMORROW_URL = os.environ.get("WEATHER_TOMORROW_URL", URL.rstrip("/") + "/ngay-mai")
WEEK_URL = os.environ.get("WEATHER_WEEK_URL", URL.rstrip("/") + "/7-ngay-toi")
MULTIDAY_CLASS = os.environ.get("WEATHER_MULTIDAY_CLASS", "card-body pb-0 pt-0")
MULTIDAY_REFRESH_SEC = int(os.environ.get("WEATHER_MULTIDAY_REFRESH_SEC", "10800"))  # 3 hours


log = make_logger("weather")


# thoitiet.vn redesign (2026-11): the old "col-12 col-md-8" / "card-body pb-0 pt-0" wrappers are gone,
# replaced by nm-* / hn-* panels. Rather than chase fragile class names, scrape the whole page text
# once and parse it with regex; only the "now" hero is read class-scoped so its natural-language
# summary sentence comes out clean. Still PLAIN code, no AI.
HERO_CLASSES = ["nm-hero hn-hero", "hn-now-wrap", "hn-now"]


def fetch(url):
    """Return (full_page_text, soup)."""
    r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    return soup.get_text(" ", strip=True), soup


def _hero_text(soup):
    """The "now" panel text, e.g. "31° C Mây cụm Cảm giác như 37° · Thấp/Cao 25° / 32° <summary>"."""
    for cls in HERO_CLASSES:
        el = soup.find(class_=cls)
        if el:
            t = el.get_text(" ", strip=True)
            if "Cảm giác" in t:
                return t
    return ""


def parse_weather(txt, soup=None, hours=HOURS):
    """Parsed with PLAIN code (no AI). Current conditions + the site's own natural-language outlook,
    the part-of-day breakdown, and the next N hourly slots."""
    now = datetime.now()
    lines = [f"Thời tiết {LOCATION} — cập nhật {now:%H:%M ngày %d/%m}:"]
    hero = (_hero_text(soup) if soup is not None else "") or txt

    # "31° C Mây cụm Cảm giác như 37° · Thấp/Cao 25° / 32°" -> temp, cond, feels-like, low/high.
    mcur = re.search(
        r"([\d.]+)°\s*C?\s*(.+?)\s*Cảm giác như\s*([\d.]+)°"
        r"(?:\s*·\s*Thấp/Cao\s*([\d.]+)°\s*/\s*([\d.]+)°)?",
        hero,
    )
    summary = ""
    if mcur:
        cur = (
            f"Hiện tại: {mcur.group(2).strip()}, {round(float(mcur.group(1)))}°C "
            f"(cảm giác {round(float(mcur.group(3)))}°)"
        )
        if mcur.group(4):
            cur += f", thấp/cao {round(float(mcur.group(4)))}°/{round(float(mcur.group(5)))}°"
        hum = re.search(r"Độ ẩm\s*(\d+)\s*%", txt)
        wind = re.search(r"Gió\s*([\d.,]+)\s*km/h", txt)
        if hum:
            cur += f", độ ẩm {hum.group(1)}%"
        if wind:
            cur += f", gió {wind.group(1)} km/h"
        lines.append(cur + ".")
        # The site appends a plain-Vietnamese outlook right after the hero numbers -- great MC material.
        tail = hero[mcur.end():].strip(" ·")
        summary = re.split(r"\s{2,}|Độ ẩm|Chi tiết", tail)[0].strip()
    if summary:
        lines.append("Nhận định: " + summary)

    # Part-of-day breakdown, e.g. "Chiều · đang diễn ra 12 – 18h 31° Mây cụm 17% Tối 18 – 24h 25–30° Mưa nhẹ 100%"
    per = re.findall(
        r"(Sáng|Trưa|Chiều|Tối|Đêm)\s*(?:·[^0-9]*)?\d{1,2}\s*[–-]\s*\d{1,2}h\s+([\d–-]+)°\s+(.+?)\s+(\d+)%",
        txt,
    )
    seen_p, pout = set(), []
    for name, temp, cond, rain in per:
        if name in seen_p:
            continue
        seen_p.add(name)
        pout.append(f"{name} {temp}° {cond.strip()} (mưa {rain}%)")
    if pout:
        lines.append("Theo buổi: " + "; ".join(pout) + ".")

    # Hourly, raw text "Bây giờ 31° 17% 16:00 31° 0% 17:00 31° 0% ..." within the "24 giờ tới" region.
    i = txt.find("24 giờ tới")
    j = txt.find("Ngày mai", i) if i >= 0 else -1
    region = txt[i:j] if i >= 0 and j > i else txt
    rows = re.findall(r"(\d{1,2}):00\s+([\d]+)°\s+(\d+)%", region)
    seen, out = set(), []
    for hh, temp, rain in rows:
        if hh in seen:
            continue
        seen.add(hh)
        out.append(f"{int(hh)}h {temp}° (mưa {rain}%)")
        if len(out) >= hours:
            break
    if out:
        lines.append("Theo giờ: " + "; ".join(out) + ".")
    return "\n".join(lines)


def parse_tomorrow(txt, soup=None):
    """Parsed with PLAIN code (no AI). Tomorrow's low/high and part-of-day breakdown from /ngay-mai,
    e.g. "Thấp / Cao 25.2° / 31.8° ... Đêm 00:00 – 06:00 25–26° Mưa nhẹ 100% Sáng 06:00 – 12:00 ..."."""
    lines = [f"Thời tiết ngày mai {LOCATION}:"]
    hi = re.search(r"Thấp\s*/\s*Cao\s*([\d.]+)°\s*/\s*([\d.]+)°", txt)
    if hi:
        lines.append(f"Thấp/cao {round(float(hi.group(1)))}°/{round(float(hi.group(2)))}°.")
    per = re.findall(
        r"(Đêm|Sáng|Trưa|Chiều|Tối)\s+(\d{2}):\d{2}\s*[–-]\s*(\d{2}):\d{2}\s+([\d–-]+)°\s+(.+?)\s+(\d+)%",
        txt,
    )
    pout = [f"{n} {t}° {c.strip()} (mưa {r}%)" for n, _a, _b, t, c, r in per]
    if pout:
        lines.append("Theo buổi: " + "; ".join(pout) + ".")
    return "\n".join(lines)


def parse_week(txt, soup=None):
    """Parsed with PLAIN code (no AI). Per-day high/low/rain for the coming week from /7-ngay-toi,
    raw text "Hôm nay 24/11 33° 25° 100% Ngày mai 25/11 31° 25° 100% T5 26/11 33° 24° 100% ..."."""
    lines = [f"Dự báo 7 ngày tới {LOCATION}:"]
    rows = re.findall(
        r"(Hôm nay|Ngày mai|T[2-7]|CN)\s+(\d{2}/\d{2})\s+([\d]+)°\s+([\d]+)°\s+(\d+)%", txt
    )
    seen, out = set(), []
    for day, dt, hi, lo, rain in rows:
        if dt in seen:
            continue
        seen.add(dt)
        out.append(f"{day} {dt}: {lo}–{hi}° (mưa {rain}%)")
    if out:
        lines.append("; ".join(out) + ".")
    return "\n".join(lines)


_cache = {"result": "", "updated": 0.0, "ok": False, "failed_at": 0.0}
_lock = threading.Lock()
_multiday_cache = {
    "tomorrow": {"result": "", "updated": 0.0, "ok": False, "failed_at": 0.0},
    "week": {"result": "", "updated": 0.0, "ok": False, "failed_at": 0.0},
}
_multiday_lock = threading.Lock()
# One scrape at a time per page; a request arriving mid-scrape uses the cache.
_refresh_lock = threading.Lock()
_multiday_refresh_locks = {"tomorrow": threading.Lock(), "week": threading.Lock()}
MULTIDAY_SOURCES = {
    "tomorrow": (TOMORROW_URL, parse_tomorrow),
    "week": (WEEK_URL, parse_week),
}


def refresh():
    try:
        txt, soup = fetch(URL)
        if not txt.strip():
            raise ValueError("trang trả về rỗng (parse class lỗi)")
        result = parse_weather(txt, soup)
        if "Hiện tại" not in result:
            raise ValueError("không đọc được điều kiện hiện tại (layout trang đổi?)")
        with _lock:
            _cache.update(result=result, updated=time.time(), ok=True)
        log(f"refresh OK -> dữ liệu mới:\n{result}")
    except Exception as e:
        with _lock:
            _cache.update(ok=False, failed_at=time.time())
        log(f"refresh LỖI: {e}")


def refresh_multiday(period):
    url, parser = MULTIDAY_SOURCES[period]
    try:
        txt, soup = fetch(url)
        if not txt.strip():
            raise ValueError("trang trả về rỗng (parse class lỗi)")
        result = parser(txt, soup)
        with _multiday_lock:
            _multiday_cache[period].update(result=result, updated=time.time(), ok=True)
        log(f"refresh {period} OK -> dữ liệu mới:\n{result}")
    except Exception as e:
        with _multiday_lock:
            _multiday_cache[period].update(ok=False, failed_at=time.time())
        log(f"refresh {period} LỖI: {e}")


def _refresh_due(entry, interval):
    now = time.time()
    stale = not entry["result"] or now - entry["updated"] > interval
    return stale and now - entry["failed_at"] >= RETRY_SEC


def _refresh_if_due(entry, interval, refresh_lock, do_refresh):
    """Refresh when the cache is old, but not again within RETRY_SEC of a failure and never twice at
    once. Returns whether this call refreshed."""
    if not _refresh_due(entry, interval) or not refresh_lock.acquire(blocking=False):
        return False
    try:
        if not _refresh_due(entry, interval):
            return False
        do_refresh()
        return True
    finally:
        refresh_lock.release()


def _bg_loop():
    while True:
        time.sleep(REFRESH_SEC)
        with _refresh_lock:
            refresh()


def _bg_loop_multiday():
    while True:
        time.sleep(MULTIDAY_REFRESH_SEC)
        for period in MULTIDAY_SOURCES:
            with _multiday_refresh_locks[period]:
                refresh_multiday(period)


app = FastAPI()
install_request_logging(app, "weather", log)


@app.get("/health")
def health():
    return {"status": "ok", "location": LOCATION, "url": URL,
            "cached": bool(_cache["result"]), "last_ok": _cache["ok"],
            "multiday_cached": {p: bool(c["result"]) for p, c in _multiday_cache.items()},
            "multiday_last_ok": {p: c["ok"] for p, c in _multiday_cache.items()}}


@app.get("/weather")
def weather(request: Request, format: str = "json"):
    # If the cache is older than the refresh interval, refresh right now (synchronously)
    refreshed = _refresh_if_due(_cache, REFRESH_SEC, _refresh_lock, refresh)
    with _lock:
        result = _cache["result"]
        updated = _cache["updated"]
        stale = (time.time() - updated) > (REFRESH_SEC * 3)
    client = request.client.host if request.client else "?"
    log(f"GET /weather (format={format}, từ {client}, {'làm mới' if refreshed else 'cache'}) -> trả về:\n{result}")
    if not result:
        result = f"Chưa lấy được thời tiết {LOCATION}, thử lại sau."
    if format == "text":
        return PlainTextResponse(result)
    return JSONResponse({
        "result": result,
        "location": LOCATION,
        "updated": datetime.fromtimestamp(updated).strftime("%Y-%m-%d %H:%M:%S") if updated else None,
        "stale": stale,
    })


@app.get("/weather/forecast")
def weather_forecast(request: Request, period: str = "tomorrow", format: str = "json"):
    """period: "tomorrow" (hourly for tomorrow) or "week" (per-day for the next 7 days)."""
    if period not in MULTIDAY_SOURCES:
        return JSONResponse({"error": f"period phải là một trong {list(MULTIDAY_SOURCES)}"}, status_code=400)
    refreshed = _refresh_if_due(_multiday_cache[period], MULTIDAY_REFRESH_SEC,
                                _multiday_refresh_locks[period], lambda: refresh_multiday(period))
    with _multiday_lock:
        result = _multiday_cache[period]["result"]
        updated = _multiday_cache[period]["updated"]
        stale = (time.time() - updated) > (MULTIDAY_REFRESH_SEC * 3)
    client = request.client.host if request.client else "?"
    log(f"GET /weather/forecast (period={period}, format={format}, từ {client}, {'làm mới' if refreshed else 'cache'}) -> trả về:\n{result}")
    if not result:
        result = f"Chưa lấy được dự báo cho {LOCATION}, thử lại sau."
    if format == "text":
        return PlainTextResponse(result)
    return JSONResponse({
        "result": result,
        "location": LOCATION,
        "period": period,
        "updated": datetime.fromtimestamp(updated).strftime("%Y-%m-%d %H:%M:%S") if updated else None,
        "stale": stale,
    })


if __name__ == "__main__":
    log(f"khởi động — URL={URL} port={PORT} refresh={REFRESH_SEC}s, multiday_refresh={MULTIDAY_REFRESH_SEC}s")
    refresh()  # initial load
    for period in MULTIDAY_SOURCES:
        refresh_multiday(period)
    threading.Thread(target=_bg_loop, daemon=True).start()
    threading.Thread(target=_bg_loop_multiday, daemon=True).start()
    uvicorn.run(app, host="0.0.0.0", port=PORT, access_log=False)
