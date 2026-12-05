import os
import asyncio
import requests
from plugins_func.register import register_function, ToolType, ActionResponse, Action
from plugins_func.functions.hass_init import initialize_hass_handler
from config.logger import setup_logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.connection import ConnectionHandler

TAG = __name__
logger = setup_logging()

PYTUBE_BASE = os.environ.get("PYTUBE_BASE_URL", "http://127.0.0.1:114")

# room -> (the room's speaker, its name when spoken). HA's script.play_music_playlist plays a
# playlist on a speaker through that speaker's media_player.pytube_* (HA Youtube).
ROOM_MAP = {
    "bep": ("media_player.kitchen_audio", "phòng khách ngoài"),
    "me": ("media_player.googlehome9050", "phòng mẹ"),
    "luom": ("media_player.nestmini4190", "phòng Lượm"),
}

play_music_room_function_desc = {
    "type": "function",
    "function": {
        "name": "play_music_room",
        "description": (
            "Phát nhạc YouTube tự do (theo TÊN bài hát / ca sĩ / thể loại bất kỳ) trên LOA của một phòng. "
            "Dùng khi người dùng muốn nghe một bài/ca sĩ cụ thể ở một phòng, ví dụ: 'mở nhạc Sơn Tùng ở phòng khách ngoài', "
            "'phát nhạc Đen Vâu phòng mẹ', 'nghe nhạc Trịnh ở phòng Lượm'. "
            "Khác với các playlist cố định (bolero/tân cổ/cải lương) đã có sẵn trong danh sách thiết bị. "
            "Nếu người dùng chưa nói rõ phòng nào thì hỏi lại."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Tên bài hát / ca sĩ / thể loại để tìm trên YouTube (giữ nguyên tiếng Việt).",
                },
                "room": {
                    "type": "string",
                    "enum": ["bep", "me", "luom"],
                    "description": "Phòng phát: bep (phòng khách ngoài, còn gọi là nhà bếp - cùng một loa), me (phòng mẹ), luom (phòng Lượm).",
                },
            },
            "required": ["query", "room"],
        },
    },
}


def _do_play(conn, query, room):
    speaker, _ = ROOM_MAP[room]
    ha = initialize_hass_handler(conn)
    base, key = ha.get("base_url"), ha.get("api_key")
    if not base or not key:
        logger.bind(tag=TAG).error("Chưa cấu hình Home Assistant")
        return
    # 1) look up the playlist URL from the name
    r = requests.get(f"{PYTUBE_BASE}/v3/playlist_url", params={"q": query}, timeout=25)
    r.raise_for_status()
    url = r.json().get("url")
    if not url:
        logger.bind(tag=TAG).warning(f"không tìm ra playlist cho: {query}")
        return
    # 2) play it on the room's speaker, in YouTube's order: the song or singer asked for comes first
    h = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    requests.post(f"{base}/api/services/script/play_music_playlist", headers=h,
                  json={"player": speaker, "playlist": url, "shuffle": False}, timeout=10).raise_for_status()
    logger.bind(tag=TAG).info(f"play_music_room: {query} -> {room} ({speaker}) url={url}")


@register_function("play_music_room", play_music_room_function_desc, ToolType.SYSTEM_CTL)
def play_music_room(conn, query: str, room: str):
    try:
        if room not in ROOM_MAP:
            return ActionResponse(action=Action.RESPONSE, result="?",
                                  response="Phòng nào vậy mày? Bếp, phòng mẹ hay phòng Lượm?")
        roomname = ROOM_MAP[room][1]
        if not conn.loop.is_running():
            return ActionResponse(action=Action.RESPONSE, result="busy", response="Khoan chút nha mày.")
        # run in the background (blocking HTTP calls) so it doesn't block the event loop
        # run_coroutine_threadsafe: plugins run on a worker thread, where loop.create_task is unsafe.
        task = asyncio.run_coroutine_threadsafe(_run(conn, query, room), conn.loop)

        def done(f):
            try:
                f.result()
            except Exception as e:
                logger.bind(tag=TAG).error(f"play_music_room lỗi: {e}")

        task.add_done_callback(done)
        return ActionResponse(action=Action.RECORD, result="ok",
                              response=f"Đang mở nhạc {query} ở {roomname} nha.")
    except Exception as e:
        logger.bind(tag=TAG).error(f"play_music_room: {e}")
        return ActionResponse(action=Action.RESPONSE, result=str(e), response="Mở nhạc trục trặc rồi mày.")


async def _run(conn, query, room):
    await conn.loop.run_in_executor(None, _do_play, conn, query, room)
