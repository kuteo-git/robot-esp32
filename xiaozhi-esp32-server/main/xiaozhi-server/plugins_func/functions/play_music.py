import os
import asyncio
import re
import time
import random
import difflib
from pathlib import Path
from plugins_func.register import register_function, ToolType, ActionResponse, Action
from plugins_func.functions.play_youtube import play_local_song
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.connection import ConnectionHandler

TAG = __name__

MUSIC_CACHE = {}
PLAY_KEYWORD = "phát nhạc"

play_music_function_desc = {
    "type": "function",
    "function": {
        "name": "play_music",
        "description": "Gọi khi người dùng muốn phát nhạc hoặc một bài hát từ thư mục nhạc của máy chủ.",
        "parameters": {
            "type": "object",
            "properties": {
                "song_name": {
                    "type": "string",
                    "description": "Tên bài hát. Nếu người dùng không nói tên bài thì là 'random'. Ví dụ: ```Người dùng: mở bài Hương Tóc Mạ Non\nTham số: Hương Tóc Mạ Non``` ```Người dùng: mở nhạc đi\nTham số: random```",
                }
            },
            "required": ["song_name"],
        },
    },
}


def music_command(song_name):
    """The command handle_music_command reads. "random" is the keyword alone: any words after it
    are matched against the library as a song name."""
    return PLAY_KEYWORD if song_name == "random" else f"{PLAY_KEYWORD} {song_name}"


@register_function("play_music", play_music_function_desc, ToolType.SYSTEM_CTL)
def play_music(conn: "ConnectionHandler", song_name: str):
    try:
        music_intent = music_command(song_name)

        # Check the event loop status
        if not conn.loop.is_running():
            conn.logger.bind(tag=TAG).error("Event loop not running, cannot submit task")
            return ActionResponse(
                action=Action.RESPONSE, result="Hệ thống đang bận", response="Lát thử lại nha"
            )

        # Submit the async task
        # run_coroutine_threadsafe: plugins run on a worker thread, where loop.create_task is unsafe.
        task = asyncio.run_coroutine_threadsafe(
            handle_music_command(conn, music_intent), conn.loop
        )

        # Non-blocking callback handling
        def handle_done(f):
            try:
                f.result()  # success logic can be handled here
                conn.logger.bind(tag=TAG).info("Playback complete")
            except Exception as e:
                conn.logger.bind(tag=TAG).error(f"Playback failed: {e}")

        task.add_done_callback(handle_done)

        return ActionResponse(
            action=Action.RECORD, result="Đã nhận lệnh", response="Đang mở nhạc cho mày nè"
        )
    except Exception as e:
        conn.logger.bind(tag=TAG).error(f"Error handling music intent: {e}")
        return ActionResponse(
            action=Action.RESPONSE, result=str(e), response="Phát nhạc bị lỗi rồi"
        )


def _extract_song_name(text):
    """Extract the song name from the user's input"""
    for keyword in [PLAY_KEYWORD]:
        if keyword in text:
            parts = text.split(keyword)
            if len(parts) > 1:
                return parts[1].strip()
    return None


def _find_best_match(potential_song, music_files):
    """Find the best-matching song"""
    best_match = None
    highest_ratio = 0

    for music_file in music_files:
        song_name = os.path.splitext(music_file)[0]
        ratio = difflib.SequenceMatcher(None, potential_song, song_name).ratio()
        if ratio > highest_ratio and ratio > 0.4:
            highest_ratio = ratio
            best_match = music_file
    return best_match


def get_music_files(music_dir, music_ext):
    music_dir = Path(music_dir)
    music_files = []
    music_file_names = []
    for file in music_dir.rglob("*"):
        # Check if it's a file
        if file.is_file():
            # Get the file extension
            ext = file.suffix.lower()
            # Check if the extension is in the list
            if ext in music_ext:
                # Add the relative path
                music_files.append(str(file.relative_to(music_dir)))
                music_file_names.append(
                    os.path.splitext(str(file.relative_to(music_dir)))[0]
                )
    return music_files, music_file_names


def initialize_music_handler(conn: "ConnectionHandler"):
    global MUSIC_CACHE
    if MUSIC_CACHE == {}:
        plugins_config = conn.config.get("plugins", {})
        if "play_music" in plugins_config:
            MUSIC_CACHE["music_config"] = plugins_config["play_music"]
            MUSIC_CACHE["music_dir"] = os.path.abspath(
                MUSIC_CACHE["music_config"].get("music_dir", "./music")  # default path override
            )
            MUSIC_CACHE["music_ext"] = MUSIC_CACHE["music_config"].get(
                "music_ext", (".mp3", ".wav", ".p3")
            )
            MUSIC_CACHE["refresh_time"] = MUSIC_CACHE["music_config"].get(
                "refresh_time", 60
            )
        else:
            MUSIC_CACHE["music_dir"] = os.path.abspath("./music")
            MUSIC_CACHE["music_ext"] = (".mp3", ".wav", ".p3")
            MUSIC_CACHE["refresh_time"] = 60
        # Get the music file list
        MUSIC_CACHE["music_files"], MUSIC_CACHE["music_file_names"] = get_music_files(
            MUSIC_CACHE["music_dir"], MUSIC_CACHE["music_ext"]
        )
        MUSIC_CACHE["scan_time"] = time.time()
    return MUSIC_CACHE


async def handle_music_command(conn: "ConnectionHandler", text):
    initialize_music_handler(conn)
    global MUSIC_CACHE

    """Handle the music playback command"""
    clean_text = re.sub(r"[^\w\s]", "", text).strip()
    conn.logger.bind(tag=TAG).debug(f"Check if music command: {clean_text}")

    # Try to match a specific song name
    if os.path.exists(MUSIC_CACHE["music_dir"]):
        if time.time() - MUSIC_CACHE["scan_time"] > MUSIC_CACHE["refresh_time"]:
            # Refresh the music file list
            MUSIC_CACHE["music_files"], MUSIC_CACHE["music_file_names"] = (
                get_music_files(MUSIC_CACHE["music_dir"], MUSIC_CACHE["music_ext"])
            )
            MUSIC_CACHE["scan_time"] = time.time()

        potential_song = _extract_song_name(clean_text)
        if potential_song:
            best_match = _find_best_match(potential_song, MUSIC_CACHE["music_files"])
            if best_match:
                conn.logger.bind(tag=TAG).info(f"Found best matching song: {best_match}")
                await play_local_music(conn, specific_file=best_match)
                return True
    # Check if it's a generic play-music command
    await play_local_music(conn)
    return True


async def play_local_music(conn: "ConnectionHandler", specific_file=None):
    """Play a file from the music folder: `specific_file`, or one picked at random."""
    music_dir = MUSIC_CACHE["music_dir"]
    if not os.path.exists(music_dir):
        conn.logger.bind(tag=TAG).error(f"music folder missing: {music_dir}")
        return
    if not specific_file and not MUSIC_CACHE["music_files"]:
        conn.logger.bind(tag=TAG).error("no music file in the folder")
        return
    music_path = os.path.join(music_dir, specific_file or random.choice(MUSIC_CACHE["music_files"]))
    if not os.path.exists(music_path):
        conn.logger.bind(tag=TAG).error(f"selected music file does not exist: {music_path}")
        return
    await play_local_song(conn, music_path)
