import os
import glob
import json
import time
import uuid
import asyncio
import inspect
import subprocess
import requests
from plugins_func.register import register_function, ToolType, ActionResponse, Action
from core.providers.tts.dto.dto import TTSMessageDTO, SentenceType, ContentType
from config.logger import setup_logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.connection import ConnectionHandler

TAG = __name__
logger = setup_logging()

PYTUBE = os.environ.get("PYTUBE_BASE_URL", "http://127.0.0.1:114")
PYTUBE_DEVICE = os.environ.get("PYTUBE_DEVICE", "robot")           # /v3/video REQUIRES the device param (missing -> 400)
RELATED_COUNT = int(os.environ.get("YT_RELATED_COUNT", "8"))       # batch size for topping up related songs each time
MAX_SONGS = int(os.environ.get("YT_MAX_SONGS", "100"))            # cap on total songs per playlist (then stop)
DEFAULT_DUR = int(os.environ.get("YT_DEFAULT_DUR", "210"))         # fallback song length (seconds) if it can't be measured
QA_IDLE = int(os.environ.get("YT_QA_IDLE", "5"))                   # seconds of SILENCE (after answering) before resuming music
CACHED_SONGS = int(os.environ.get("YT_CACHED_SONGS", "60"))      # mp3s kept per cache folder (youtube/, mytube/)

play_youtube_function_desc = {
    "type": "function",
    "function": {
        "name": "play_youtube",
        "description": (
            "Phát nhạc YouTube NGAY TRÊN LOA ROBOT (chính con robot đang nói chuyện) theo tên bài hát hoặc ca sĩ. "
            "Dùng khi người dùng muốn nghe nhạc trên robot, ví dụ: 'mở bài Hương Tóc Mạ Non', 'hát bài ... cho tao nghe', "
            "'mở nhạc Quang Lê'. Tải TỪNG bài một, hết bài tự qua bài liên quan (như playlist). "
            "Nếu người dùng chỉ nói TÊN CA SĨ (vd 'mở nhạc Sơn Tùng', 'bài nào của Đen Vâu') thì CỨ gọi với "
            "tên ca sĩ làm query — nó sẽ phát bài NỔI NHẤT của ca sĩ đó + bài liên quan, KHÔNG cần hỏi tên bài. "
            "Chỉ hỏi lại khi không rõ TÊN CA SĨ là ai. Truyền query nguyên văn người dùng nói (kèm ca sĩ nếu có). "
            "(Khác play_music_room = phát trên LOA PHÒNG qua Home Assistant.)"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Tên bài hát (kèm ca sĩ nếu có) để tìm trên YouTube, giữ nguyên tiếng Việt có dấu.",
                },
            },
            "required": ["query"],
        },
    },
}

play_youtube_next_function_desc = {
    "type": "function",
    "function": {
        "name": "play_youtube_next",
        "description": (
            "Qua BÀI TIẾP THEO khi ĐANG phát nhạc YouTube trên robot. Dùng khi người dùng nói "
            "'qua bài', 'bài khác', 'chuyển bài', 'next', 'bài tiếp theo', 'đổi bài' trong lúc nhạc đang phát. "
            "CHỈ dùng khi đang nghe nhạc youtube; nếu muốn nghe bài CỤ THỂ thì dùng play_youtube."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
}


def _search(query, limit=3):
    try:
        r = requests.get(f"{PYTUBE}/v3/search", params={"q": query, "limit": limit}, timeout=15)
        return r.json().get("results", []) or []
    except Exception as e:
        logger.bind(tag=TAG).error(f"search '{query}': {e}")
        return []


def _music_cache_dir(conn):
    """This server's own copy of the songs it plays (plugins.play_youtube.cache_dir), apart from
    pytube's cache: pytube is reached only over HTTP, so it may move or run on another machine.
    Never under tmp/: the TTS layer deletes every file it has played from there."""
    cfg = conn.config.get("plugins", {}).get("play_youtube", {}) or {}
    return cfg.get("cache_dir") or "music_cache"


def _keep_newest(folder, keep=CACHED_SONGS):
    """Delete all but the `keep` most recent mp3s in `folder`. The songs playing and fetched ahead
    are the newest, so they stay."""
    songs = sorted(glob.glob(os.path.join(folder, "*.mp3")), key=os.path.getmtime, reverse=True)
    for old in songs[keep:]:
        try:
            os.remove(old)
        except OSError:
            pass


class YouTubeRefused(Exception):
    """pytube says YouTube refuses this address for now (its bot check): every song would be."""


def _download(video_id, cache_dir):
    """The song's local mp3, or None: have pytube download it (/v3/video), then copy the mp3 it
    serves (/v3/mp3) into this server's cache."""
    folder = os.path.join(cache_dir, "youtube")
    final = os.path.join(folder, f"{video_id}.mp3")
    if os.path.exists(final):
        os.utime(final)
        return final
    try:
        r = requests.get(f"{PYTUBE}/v3/video/{video_id}", params={"device": PYTUBE_DEVICE}, timeout=120)
        if r.status_code == 503 and (r.json() or {}).get("bot_check"):
            raise YouTubeRefused(video_id)
    except YouTubeRefused:
        raise
    except Exception as e:
        logger.bind(tag=TAG).warning(f"trigger download {video_id}: {e}")
    # Unique per call: two sessions fetching the same song at once must not write one file.
    part = os.path.join(folder, f"{video_id}.{uuid.uuid4().hex}.part")
    try:
        os.makedirs(folder, exist_ok=True)
        with requests.get(f"{PYTUBE}/v3/mp3/{video_id}", params={"device": PYTUBE_DEVICE},
                          stream=True, timeout=(5, 60)) as r:
            if r.status_code != 200:
                logger.bind(tag=TAG).warning(f"mp3 {video_id}: HTTP {r.status_code}")
                return None
            with open(part, "wb") as f:
                for chunk in r.iter_content(chunk_size=256 * 1024):
                    f.write(chunk)
        os.replace(part, final)
    except Exception as e:
        logger.bind(tag=TAG).warning(f"copy mp3 {video_id}: {e}")
        return None
    finally:
        if os.path.exists(part):
            os.remove(part)
    _keep_newest(folder)
    return final


def _download_url(song, cache_dir):
    """Fetch a song cast from myTube: its `audio_url` is an AAC file on the household's own
    server, converted here to the mp3 the playback path expects. Cached under `mytube/`, which the
    `*_{id}.mp3` glob of _download never looks into. Returns the mp3 path, or None on any failure
    (the caller already skips a song that failed to download)."""
    vid = song.get("video_id")
    folder = os.path.join(cache_dir, "mytube")
    final = os.path.join(folder, f"{vid}.mp3")
    if os.path.exists(final):
        return final
    # Unique per call: two sessions fetching the same song at once must not write one file.
    stem = os.path.join(folder, f"{vid}.{uuid.uuid4().hex}")
    m4a, mp3 = f"{stem}.m4a.part", f"{stem}.mp3.part"
    try:
        os.makedirs(folder, exist_ok=True)
        with requests.get(song["audio_url"], stream=True, timeout=(5, 60)) as r:
            r.raise_for_status()
            with open(m4a, "wb") as f:
                for chunk in r.iter_content(chunk_size=256 * 1024):
                    f.write(chunk)
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", m4a, "-vn", "-c:a", "libmp3lame", "-q:a", "4", "-f", "mp3", mp3],
            check=True, capture_output=True, timeout=300,
        )
        os.replace(mp3, final)
        _keep_newest(folder)
        return final
    except Exception as e:
        logger.bind(tag=TAG).warning(f"mytube download {vid}: {e}")
        return None
    finally:
        for part in (m4a, mp3):
            if os.path.exists(part):
                os.remove(part)


def _fetch(song, cache_dir):
    """The song's local mp3, from myTube's `audio_url` or through pytube; None on failure."""
    if song.get("audio_url"):
        return _download_url(song, cache_dir)
    return _download(song.get("video_id"), cache_dir)


def _begun(task):
    """True once a download task has handed its work to a thread, which a cancel cannot stop."""
    return inspect.getcoroutinestate(task.get_coro()) != inspect.CORO_CREATED


def _related(video_id, limit=RELATED_COUNT):
    try:
        r = requests.get(f"{PYTUBE}/v3/related/{video_id}", params={"limit": limit}, timeout=15)
        return r.json().get("results", []) or []
    except Exception as e:
        logger.bind(tag=TAG).warning(f"related {video_id}: {e}")
        return []


def _mp3_duration(path):
    """Song length (seconds) read from the mp3 file via ffprobe; 0 if it can't be measured."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration", "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=10,
        )
        return int(float(out.stdout.strip()))
    except Exception:
        return 0


def _say(conn, text):
    conn.tts.tts_text_queue.put(
        TTSMessageDTO(
            sentence_id=conn.sentence_id,
            sentence_type=SentenceType.MIDDLE,
            content_type=ContentType.TEXT,
            content_detail=text,
        )
    )


def _queue_file(conn, path):
    conn.tts.tts_text_queue.put(
        TTSMessageDTO(
            sentence_id=conn.sentence_id,
            sentence_type=SentenceType.MIDDLE,
            content_type=ContentType.FILE,
            content_file=path,
        )
    )


@register_function("play_youtube", play_youtube_function_desc, ToolType.SYSTEM_CTL)
def play_youtube(conn: "ConnectionHandler", query: str):
    try:
        if not conn.loop.is_running():
            return ActionResponse(action=Action.RESPONSE, response="Hệ thống đang bận, lát thử lại nha")
        # Plugins run in a worker thread (plugin_executor), so the session is handed to the loop.
        task = asyncio.run_coroutine_threadsafe(_play(conn, query), conn.loop)

        def _log_done(f):
            try:
                f.result()
            except Exception as e:
                conn.logger.bind(tag=TAG).error(f"play_youtube: {e}")

        task.add_done_callback(_log_done)
        return ActionResponse(action=Action.RECORD, result="ok", response="Để tao tìm bài đó nha")
    except Exception as e:
        logger.bind(tag=TAG).error(f"play_youtube error: {e}")
        return ActionResponse(action=Action.RESPONSE, response="Mở nhạc bị lỗi rồi")


play_youtube_stop_function_desc = {
    "type": "function",
    "function": {
        "name": "play_youtube_stop",
        "description": (
            "TẮT/DỪNG hẳn nhạc YouTube đang phát trên robot. Dùng khi người dùng nói 'tắt nhạc', "
            "'dừng nhạc', 'thôi không nghe nữa', 'stop' trong lúc đang nghe nhạc youtube trên robot."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
}


@register_function("play_youtube_next", play_youtube_next_function_desc, ToolType.SYSTEM_CTL)
def play_youtube_next(conn: "ConnectionHandler"):
    """Request to skip: sets the skip flag, the waiting _play task will move to the next song right away."""
    if not getattr(conn, "_yt_session", None):
        return ActionResponse(action=Action.RESPONSE, response="Có nhạc đâu mà qua bài")
    conn._yt_skip = 1
    return ActionResponse(action=Action.RECORD, result="ok", response="Ừ qua bài tiếp nha")


@register_function("play_youtube_stop", play_youtube_stop_function_desc, ToolType.SYSTEM_CTL)
def play_youtube_stop(conn: "ConnectionHandler"):
    """Stop the music: clears the session -> the _play task stops on its own (no resume after answering)."""
    if not getattr(conn, "_yt_session", None):
        return ActionResponse(action=Action.RESPONSE, response="Đang có nhạc đâu")
    conn._yt_session = None
    return ActionResponse(action=Action.RESPONSE, response="Ừ tắt nhạc nha")


def _trim_mp3(path, start_sec):
    """Trim the mp3 starting at start_sec (to resume at the exact spot). The trimmed file goes into
    the 'seek/' subdir so it does NOT get picked up by _download's glob. Returns the trimmed path,
    or the original path on error."""
    try:
        d = os.path.join(os.path.dirname(path), "seek")
        os.makedirs(d, exist_ok=True)
        out = os.path.join(d, f"{int(start_sec)}_{os.path.basename(path)}")
        subprocess.run(
            ["ffmpeg", "-y", "-ss", str(int(start_sec)), "-i", path, "-c", "copy", out],
            capture_output=True, timeout=20,
        )
        return out if os.path.exists(out) and os.path.getsize(out) > 0 else path
    except Exception as e:
        logger.bind(tag=TAG).warning(f"trim {path}@{start_sec}: {e}")
        return path


def _conn_closed(conn):
    """True once the connection is gone, so playback stops with it.

    Nothing else notices: every send in this module swallows its exception (a dead socket must not
    take the loop down mid-song), the session id belongs to the connection object itself and so
    stays "current" forever, and the queue tops itself up with related songs. An orphaned loop
    therefore keeps waiting out songs and DOWNLOADING the next one into a socket nobody is reading
    -- observed running for 2 hours and ~24 songs after the app closed the socket at 07:42, which is
    also what a "stop" that arrives as a disconnect looks like."""
    stop_event = getattr(conn, "stop_event", None)
    return stop_event is not None and stop_event.is_set()


async def _wait_song(conn, session, dur, song, seek=0, full_dur=None):
    """Wait out the song. [dur] is how long THIS audio actually runs (a resumed/seeked song is
    trimmed, so shorter than the track); [seek] is where in the track that audio starts and
    [full_dur] the whole track's length, so reported positions stay on the real timeline instead of
    snapping back to 0 after every resume. Returns (status, waited) — status: 'stop'/'next'/'skip'/
    'interrupt'/'paused'/'seek'; waited = seconds of THIS audio played."""
    waited = 0
    while waited < dur:
        await asyncio.sleep(1)
        waited += 1
        if getattr(conn, "_yt_session", None) != session or _conn_closed(conn):
            return "stop", waited
        if getattr(conn, "_yt_skip", 0):
            conn._yt_skip = 0
            return "skip", waited        # "skip" via the tool -> must INTERRUPT the currently-playing audio
        if getattr(conn, "_yt_seek_to", None) is not None:
            return "seek", waited        # panel scrubbed the position -> replay this song from there
        if getattr(conn, "_yt_web_paused", False):
            return "paused", waited      # web UI paused -> distinct from client_abort, no "listening" flow
        if getattr(conn, "client_abort", False):
            return "interrupt", waited  # user interrupted the music to ask something
        if waited % 3 == 0:
            await _send_now_playing(conn, song, state="playing",
                                    duration_s=full_dur or dur, position_s=seek + waited)
    return "next", waited                # song ended naturally -> move to the next one smoothly (no interrupt)


async def _wait_qa_done(conn, session):
    """After the user interrupts the music: wait until the Q&A is FULLY done before resuming. Returns
    'stop'/'next'/'resume'. Uses client_is_speaking (True the whole time it's answering, INCLUDING the
    gap while calling a tool/REQLLM) instead of queue.empty (empty during that gap too -> would resume
    too early and cut off the answer)."""
    idle = 0
    abort_silence = 0
    for _ in range(300):
        await asyncio.sleep(1)
        if getattr(conn, "_yt_session", None) != session or _conn_closed(conn):
            return "stop"
        if getattr(conn, "_yt_skip", 0):
            conn._yt_skip = 0
            return "next"
        if getattr(conn, "client_abort", False):
            # Interrupted but hasn't asked anything yet (waiting for the user to speak).
            abort_silence += 1
            idle = 0
            if abort_silence >= 12:   # interrupted for 12s with nothing said (false wake) -> resume anyway
                return "resume"
            continue
        abort_silence = 0
        if getattr(conn, "client_is_speaking", False) or not conn.tts.tts_text_queue.empty():
            idle = 0  # the robot is answering (or calling a tool) -> WAIT
        else:
            idle += 1
            if idle >= QA_IDLE:       # quiet long enough after answering -> resume the music
                return "resume"
    return "resume"


async def _send_music(conn, state):
    """Tell the R1 app to change the LED when play_youtube starts/stops (type=music, state=start|stop)."""
    try:
        await conn.websocket.send(json.dumps({"type": "music", "state": state}))
    except Exception:
        pass


async def _interrupt_device_audio(conn):
    """Stop what the device is playing RIGHT NOW. Reassigning/pausing a session only stops this
    server-side loop -- audio already queued and buffered on the R1 keeps sounding -- so every
    takeover/skip/pause/seek has to clear the queue AND tell the device to stop. A wake-word
    barge-in gets this for free via handleAbortMessage; nothing the control panel does does."""
    conn.clear_queues()
    try:
        await conn.websocket.send(
            json.dumps({"type": "tts", "state": "stop", "session_id": conn.session_id})
        )
    except Exception:
        pass


async def _wait_paused(conn, session):
    """After the web UI pauses (media_pause): wait for media_resume/media_next/media_stop or a new
    session, without ever entering the spoken-interruption flow _wait_qa_done drives -- pausing from
    a web page must not make the robot start listening. Returns 'stop'/'next'/'resume'."""
    for _ in range(3600):  # up to 1 hour paused before giving up
        await asyncio.sleep(1)
        if getattr(conn, "_yt_session", None) != session or _conn_closed(conn):
            return "stop"
        if getattr(conn, "_yt_skip", 0):
            conn._yt_skip = 0
            return "next"
        if getattr(conn, "_yt_seek_to", None) is not None:
            return "resume"  # scrubbing while paused resumes from the new spot
        if not getattr(conn, "_yt_web_paused", False):
            return "resume"
    return "stop"


async def _send_now_playing(conn, song, state, duration_s=0, position_s=0):
    """Push the current now-playing snapshot to the client (Media Player tab's Now Playing card).
    state: 'downloading' | 'playing' | 'stopped'. song=None when state='stopped'."""
    try:
        await conn.websocket.send(json.dumps({
            "type": "media_now_playing",
            "state": state,
            "video_id": song.get("video_id") if song else None,
            "title": song.get("title", "") if song else "",
            "artist": song.get("artist", "") if song else "",
            "thumbnail": song.get("thumbnail", "") if song else "",
            "duration_s": duration_s,
            "position_s": position_s,
        }))
    except Exception:
        pass


async def _push_queue(conn, queue):
    """Push the current (upcoming) queue to the client (Media Player tab's list). Related-song
    top-ups only carry video_id/title/artist (see pytube_api's /v3/related) -- thumbnail/duration
    are blank for those until/unless the client looks them up, which control.html doesn't need to."""
    try:
        items = [{
            "video_id": s.get("video_id"),
            "title": s.get("title", ""),
            "artist": s.get("artist", ""),
            "thumbnail": s.get("thumbnail", ""),
            "duration": s.get("duration", ""),
        } for s in queue]
        await conn.websocket.send(json.dumps({"type": "media_queue", "items": items}))
    except Exception:
        pass


def _take_upcoming(conn, session, queue, playlist, played):
    """The edited upcoming list a phone sent (`handle_media_queue`), if one waits for this session.
    Returns the queue and the panel's playlist to go on with: the songs already consumed stay at
    the top of the playlist, the edit replaces the rest. A song in the edit that already played
    plays again: the edit is what the household asked for."""
    pending = getattr(conn, "_yt_upcoming", None)
    if not pending:
        return queue, playlist, False
    conn._yt_upcoming = None
    owner, upcoming = pending
    if owner != session:
        return queue, playlist, False
    consumed = playlist[:max(0, len(playlist) - len(queue))]
    played.difference_update(s.get("video_id") for s in upcoming)
    return list(upcoming), consumed + list(upcoming), True


async def _play_queue(conn, initial_queue, start_index=0, interrupt_current=False):
    """Core playback loop: session setup, endless-queue top-up (related songs), per-song
    play/wait/interrupt/pause handling. Shared by the voice-triggered search path (play_youtube)
    and the web-triggered caller-supplied-list path (play_media_queue)."""
    my_session = time.time()
    # The next song's download as (video_id, task), started while the current song plays so the
    # household does not hear it download between songs. One song ahead at most.
    ahead = None
    async with conn.turn_guard() as guard:
        try:
            had_session = bool(getattr(conn, "_yt_session", None))
            # Claim the session BEFORE clearing below, so the outgoing session's post-download guard
            # (`_yt_session != my_session -> break`) stops it re-queueing audio after we flush.
            conn._yt_session = my_session
            conn._yt_upcoming = None
            conn._yt_skip = 0
            conn._yt_web_paused = False
            if interrupt_current and had_session:
                # Taking over from a playlist that is already sounding. Reassigning the session only
                # stops the old loop at its next 1s tick -- it does NOT stop audio already queued and
                # buffered on the device, so the previous song keeps playing and the new one waits
                # behind it. A VOICE takeover gets this for free (the wake word sends an abort ->
                # handleAbortMessage clears the queue); a web tap sends no abort, so do it here. Same
                # two steps the "skip" branch below relies on.
                logger.bind(tag=TAG).info("play_youtube: taking over an active session -> flush queued audio")
                await _interrupt_device_audio(conn)
            # A web-triggered play never goes through startToChat (the only path that clears this), so a
            # leftover abort from an earlier barge-in would silently drop EVERY audio packet in
            # sendAudioHandle -- the song downloads and reports "playing" while nothing comes out of the
            # speaker. Starting a playlist is explicit user intent: the previous turn is over.
            conn.client_abort = False
            cache_dir = _music_cache_dir(conn)

            # `playlist` is what the panel DISPLAYS -- the full list, which never shrinks as songs are
            # consumed, so tapping the 3rd song doesn't make the first two disappear from the list.
            # `queue` is the working list actually played from, starting at the song that was tapped.
            playlist = list(initial_queue)
            if not 0 <= start_index < len(playlist):
                start_index = 0
            queue = playlist[start_index:]
            # myTube owns a cast's queue and sends the next song itself when this one ends, so a
            # related-song top-up here would play something the household never queued.
            from_mytube = any(s.get("source") == "mytube" for s in playlist)
            played = set()
            intent_llm = conn.intent_type == "intent_llm"
            turn_open = False

            def _open_turn():
                if intent_llm:
                    conn.tts.tts_text_queue.put(
                        TTSMessageDTO(sentence_id=conn.sentence_id, sentence_type=SentenceType.FIRST, content_type=ContentType.ACTION)
                    )
                    guard.opened()

            def _close_turn():
                # NOT gated on intent_llm, unlike _open_turn: in function_call mode the turn is
                # opened for us by the automatic FIRST that tts/base.py emits for the announce, so
                # something must still close it or the device stays in "đang trả lời" forever
                # (pause / end of playlist with nobody talking to it afterwards). A LAST with no
                # turn open is harmless -- it just re-sends the tts "stop" message.
                logger.bind(tag=TAG).info(f"play_youtube: close turn (sid={conn.sentence_id})")
                conn.tts.tts_text_queue.put(
                    TTSMessageDTO(sentence_id=conn.sentence_id, sentence_type=SentenceType.LAST, content_type=ContentType.ACTION)
                )
                guard.closed()

            idx = 0
            first_turn = True
            resume = False  # True = replay the current song (after the user interrupted to ask something)
            await _send_music(conn, "start")   # -> tells the R1 app to turn on the music LED
            await _push_queue(conn, playlist)
            while True:
                # An edit is taken between songs, never over one being replayed (a resume or a scrub
                # puts the current song back at the front): it waits for that song to end.
                if not resume:
                    queue, playlist, edited = _take_upcoming(conn, my_session, queue, playlist, played)
                    if edited:
                        await _push_queue(conn, playlist)
                if not queue:
                    break
                if getattr(conn, "_yt_session", None) != my_session or _conn_closed(conn):
                    break
                if idx >= MAX_SONGS:   # reached MAX_SONGS -> stop (don't play forever)
                    logger.bind(tag=TAG).info(f"play_youtube: đủ {MAX_SONGS} bài -> dừng playlist")
                    break
                song = queue.pop(0)
                vid = song.get("video_id")
                if not resume and (not vid or vid in played):
                    continue
                # A prefetch serves only the song it was started for, coming up fresh. Anything else
                # coming first (an edit, a related top-up) drops it; a replay of the current song
                # keeps one already downloading, so that song is never fetched twice at once.
                prefetched = None
                if ahead and ahead[0] == vid and not resume:
                    prefetched, ahead = ahead[1], None
                elif ahead and not (resume and _begun(ahead[1])):
                    ahead[1].cancel()
                    ahead = None
                if not resume:
                    played.add(vid)
                    # Top up when the queue is about to run dry -> plays UNLIMITED (a chain of related songs).
                    if len(queue) < 2 and not from_mytube:
                        # Exclude everything already on the playlist too, not just the unplayed queue,
                        # so a top-up can't re-add a song the user can still see further up the list.
                        have = (played | {q.get("video_id") for q in queue}
                                | {p.get("video_id") for p in playlist})
                        for r in await asyncio.to_thread(_related, vid, RELATED_COUNT):
                            if r.get("video_id") and r.get("video_id") not in have:
                                queue.append(r)
                                playlist.append(r)
                        await _push_queue(conn, playlist)

                title = song.get("title") or vid or ""
                artist = song.get("artist", "")

                # Open a turn if not already open (start of the playlist OR after being interrupted). After
                # being interrupted, do NOT create a new sentence_id (the old id already had LAST -> the
                # device would ignore a FIRST with a duplicate id).
                if not turn_open:
                    if not first_turn:
                        # Do NOT create a new sentence_id (races with the stream that just finished answering
                        # -> FIRST gets dropped -> audio tagged with the old sid -> sendAudioMessage drops it).
                        # Just reuse the current conn.sentence_id for consistency.
                        conn.client_abort = False  # resume = a fresh play -> clear the abort flag, otherwise the pipeline drops it
                    first_turn = False
                    _open_turn()
                    turn_open = True

                # Announce "loading" BEFORE downloading (the trailing period -> synth + play RIGHT AWAY, no wait for the download).
                # A scrub re-enters this loop for the SAME song and must stay silent: announcing every
                # drag of the seek bar would talk over the music constantly.
                if song.get("_silent"):
                    announce = None
                elif resume:
                    announce = f"Phát tiếp bài {title} nha."
                elif idx == 0:
                    announce = f"Đang tải bài {title}" + (f" của {artist}" if artist else "") + "."
                else:
                    announce = f"Tiếp theo nha, đang tải bài {title}."
                resume = False
                if announce:
                    conn.tts.store_tts_text(conn.sentence_id, announce)
                    _say(conn, announce)
                    logger.bind(tag=TAG).info(f"play_youtube: {announce}")
                await _send_now_playing(conn, song, state="downloading")

                try:
                    path = await prefetched if prefetched else None
                    if not path:
                        path = await asyncio.to_thread(_fetch, song, cache_dir)
                except YouTubeRefused:
                    # Skipping on would ask again for every song in the queue, and each ask is more
                    # traffic from an address YouTube already suspects.
                    logger.bind(tag=TAG).warning(f"play_youtube: YouTube bot check on {vid} -> stop")
                    _say(conn, "YouTube đang tạm chặn nhà mình, vài phút nữa bảo tao mở lại nha.")
                    break
                if getattr(conn, "_yt_session", None) != my_session or _conn_closed(conn):
                    break
                if not path:
                    _say(conn, f"Bài {title} tải lỗi, tao bỏ qua nha.")
                    continue

                seek = song.get("_seek", 0)
                # Measure the WHOLE track from the untrimmed file: a trimmed mp3 copied with `-c copy`
                # can keep the original Xing header, so probing the trimmed file can report the full
                # length back and inflate every total.
                full_dur = (await asyncio.to_thread(_mp3_duration, path)
                            or _parse_dur(song.get("duration")) or DEFAULT_DUR)
                play_path = await asyncio.to_thread(_trim_mp3, path, seek) if seek > 0 else path
                if seek > 0 and play_path == path:
                    # _trim_mp3 fell back to the original (e.g. ffmpeg can't decode a corrupt cache
                    # file): the audio really does start at 0, so don't claim we resumed mid-song --
                    # that would show a wrong position and wait for time that never plays.
                    logger.bind(tag=TAG).warning(f"play_youtube: trim to {seek}s failed -> playing from the start")
                    seek = 0
                _queue_file(conn, play_path)  # download done -> auto-plays (from second 'seek' if this is a resume)
                idx += 1
                nxt = next((s for s in queue if s.get("video_id") and s["video_id"] not in played), None)
                if not ahead and nxt and idx < MAX_SONGS:
                    ahead = (nxt["video_id"], asyncio.create_task(asyncio.to_thread(_fetch, nxt, cache_dir)))
                play_dur = max(1, full_dur - seek)  # how much audio actually remains to be played
                await _send_now_playing(conn, song, state="playing", duration_s=full_dur, position_s=seek)
                result, waited = await _wait_song(conn, my_session, play_dur, song, seek, full_dur)
                if result == "stop":
                    break
                if result == "skip":
                    # "skip" via the tool has NO client_abort like a barge-in does -> the R1 keeps playing the
                    # old song's already-buffered audio. Interrupt manually: clear the queue (stop feeding the
                    # old song's audio frames) + tell the device to stop playing. The next song gets announced
                    # + queued right after (reusing the current turn) -> plays over the old one. Do NOT
                    # close/open a turn here (changing sentence_id here tends to make the device drop FIRST
                    # -> losing the next song's audio).
                    await _interrupt_device_audio(conn)
                if result == "seek":
                    # Panel scrubbed: replay this same song from the new spot, silently.
                    target = getattr(conn, "_yt_seek_to", None) or 0
                    conn._yt_seek_to = None
                    await _interrupt_device_audio(conn)  # else pre-seek audio plays over the new position
                    queue.insert(0, dict(song, _seek=max(0, int(target)), _silent=True))
                    resume = True
                if result == "paused":
                    # Web UI paused (not a spoken interruption) -> wait for resume/next/stop without ever
                    # entering the "listening for a question" flow _wait_qa_done drives. Marking the
                    # session paused only stops this loop -- the audio already queued/buffered on the
                    # device plays on -- so flush it, exactly like skip/takeover do.
                    pos = max(0, seek + waited)
                    await _interrupt_device_audio(conn)
                    await _send_now_playing(conn, song, state="paused", duration_s=full_dur, position_s=pos)
                    # Nothing will be spoken until the user resumes, which can be never -- close the
                    # turn so the device goes back to listening instead of sitting in "đang trả lời".
                    # Resuming re-opens it: the next announce carries its own FIRST.
                    if turn_open:
                        _close_turn()
                        turn_open = False
                    cont = await _wait_paused(conn, my_session)
                    if cont == "stop":
                        break
                    if cont == "resume":
                        target = getattr(conn, "_yt_seek_to", None)
                        if target is not None:      # scrubbed while paused -> resume from there instead
                            conn._yt_seek_to = None
                            pos = max(0, int(target))
                        queue.insert(0, dict(song, _seek=pos))
                        resume = True
                    # cont == "next" -> move to the next song (the loop re-opens the turn it just closed)
                if result == "interrupt":
                    # User interrupted the music to ask/say something -> the abort already closed the music turn
                    # (sentence_id will change) -- tell the guard too, so an exception while no turn is open
                    # (waiting on _wait_qa_done) doesn't try to close a turn that isn't ours anymore.
                    turn_open = False
                    guard.closed()
                    cont = await _wait_qa_done(conn, my_session)
                    if cont == "stop":
                        break
                    if cont == "resume":
                        pos = max(0, seek + waited - 5)  # resume at the EXACT spot (minus 5s to offset announce/buffer delay)
                        queue.insert(0, dict(song, _seek=pos))
                        resume = True
                    # cont == "next" -> move to the next song (a new turn opens on the next loop)

            # Close out the playback turn.
            if turn_open and getattr(conn, "_yt_session", None) == my_session:
                _close_turn()
        except Exception as e:
            logger.bind(tag=TAG).error(f"_play_queue: {e}")
            raise
        finally:
            if ahead:
                ahead[1].cancel()
            # Turn off the music LED when this playlist stops (ran out of songs / "stop the music"). Do NOT
            # turn it off if a NEW music command has already taken over the session (that session turns its
            # own LED on) -> avoids turning it off by mistake.
            cur = getattr(conn, "_yt_session", None)
            if cur is None or cur == my_session:
                await _send_music(conn, "stop")
                await _send_now_playing(conn, None, state="stopped")


async def _play(conn, query):
    results = await asyncio.to_thread(_search, query, 3)
    if not results:
        _say(conn, f"Tao không tìm thấy bài {query} trên YouTube.")
        return
    if not results[0].get("title"):
        results[0]["title"] = query  # preserve the original fallback (raw query) when search omits a title
    await _play_queue(conn, [results[0]])


async def play_media_queue(conn, songs, start_index=0):
    """Web-triggered play (Media Player tab): skip search and play the caller's own list, in order,
    starting at the song that was tapped. The panel sends the list it is DISPLAYING, so "next"
    walks the user's search results instead of jumping into YouTube's related-song radio -- the
    list you see is the list that plays. Related songs still top the queue up once the list runs
    out, preserving endless playback."""
    songs = [s for s in (songs or []) if s.get("video_id")]
    if not songs:
        return
    # interrupt_current: a web tap has no wake-word abort behind it, so this session must flush the
    # outgoing one's audio itself or the previous song just keeps playing (see _play_queue). The
    # voice path deliberately does NOT pass this -- its abort already ran, and flushing again here
    # would drop the LLM's own "Để tao tìm bài đó nha" reply that is queued at the same moment.
    await _play_queue(conn, songs, start_index=start_index, interrupt_current=True)


def _parse_dur(s):
    try:
        parts = [int(x) for x in str(s).split(":") if x != ""]
        if not parts:
            return 0
        sec = 0
        for p in parts:
            sec = sec * 60 + p
        return sec
    except Exception:
        return 0
