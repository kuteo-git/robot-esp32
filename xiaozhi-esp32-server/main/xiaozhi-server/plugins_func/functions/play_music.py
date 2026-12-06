import os
import asyncio
import re
import time
import random
import difflib
import traceback
from pathlib import Path
from plugins_func.register import register_function, ToolType, ActionResponse, Action
from core.utils.dialogue import Message
from core.providers.tts.dto.dto import TTSMessageDTO, SentenceType, ContentType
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


def _get_random_play_prompt(song_name):
    """Generate a random playback intro line"""
    # Remove the file extension
    clean_name = os.path.splitext(song_name)[0]
    prompts = [
        f"Đang mở bài {clean_name} nè.",
        f"Nghe bài {clean_name} nha.",
        f"Bài {clean_name} tới liền.",
        f"Mời nghe {clean_name}.",
    ]
    # Use random.choice directly, no seed set
    return random.choice(prompts)


async def play_local_music(conn: "ConnectionHandler", specific_file=None):
    global MUSIC_CACHE
    """Play a local music file"""
    async with conn.turn_guard(on_error="Phát nhạc bị lỗi rồi") as guard:
        try:
            if not os.path.exists(MUSIC_CACHE["music_dir"]):
                conn.logger.bind(tag=TAG).error(
                    f"音乐目录不存在: " + MUSIC_CACHE["music_dir"]
                )
                return

            # Make sure the path is correct
            if specific_file:
                selected_music = specific_file
                music_path = os.path.join(MUSIC_CACHE["music_dir"], specific_file)
            else:
                if not MUSIC_CACHE["music_files"]:
                    conn.logger.bind(tag=TAG).error("not found MP3 Music file")
                    return
                selected_music = random.choice(MUSIC_CACHE["music_files"])
                music_path = os.path.join(MUSIC_CACHE["music_dir"], selected_music)

            if not os.path.exists(music_path):
                conn.logger.bind(tag=TAG).error(f"Selected music file does not exist: {music_path}")
                return
            text = _get_random_play_prompt(selected_music)
            conn.tts.store_tts_text(conn.sentence_id, text)
            # conn.dialogue.put(Message(role="assistant", content=text))

            if conn.intent_type == "intent_llm":
                conn.tts.tts_text_queue.put(
                    TTSMessageDTO(
                        sentence_id=conn.sentence_id,
                        sentence_type=SentenceType.FIRST,
                        content_type=ContentType.ACTION,
                    )
                )
                guard.opened()
            conn.tts.tts_text_queue.put(
                TTSMessageDTO(
                    sentence_id=conn.sentence_id,
                    sentence_type=SentenceType.MIDDLE,
                    content_type=ContentType.TEXT,
                    content_detail=text,
                )
            )
            conn.tts.tts_text_queue.put(
                TTSMessageDTO(
                    sentence_id=conn.sentence_id,
                    sentence_type=SentenceType.MIDDLE,
                    content_type=ContentType.FILE,
                    content_file=music_path,
                )
            )
            # NOT gated on intent_llm, unlike the FIRST above: in function_call mode the turn is
            # opened by the automatic FIRST tts/base.py emits for the prompt text, so something
            # must still close it or the speaker stays in "đang trả lời" after the song ends.
            # A LAST with no turn open is harmless -- it just re-sends the tts "stop" message.
            conn.tts.tts_text_queue.put(
                TTSMessageDTO(
                    sentence_id=conn.sentence_id,
                    sentence_type=SentenceType.LAST,
                    content_type=ContentType.ACTION,
                )
            )
            guard.closed()

        except Exception as e:
            conn.logger.bind(tag=TAG).error(f"Failed to play music: {str(e)}")
            conn.logger.bind(tag=TAG).error(f"Detailed error: {traceback.format_exc()}")
            raise
