"""Closing a session on a server without the manager API asks it for nothing.

Every close started a thread that called the manager API's chat-title endpoint. With no API
(read_config_from_api false, the live setup) the call failed and printed a Chinese error
("生成并保存聊天标题失败 ...") to stdout on every session close.

Run: services/.venv-xiaozhi/bin/python tests/test_close_without_manager_api.py
"""
import asyncio, contextlib, io, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qa_harness import *  # noqa


async def close_prints_nothing():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        async with QAServer(FakeLLM(lambda u, n, d: "Ừ.")) as srv:
            dev = await srv.connect()
            await dev.say("chào")
            await dev.until_tts_stop()
            await dev.close()
            await asyncio.sleep(1.0)
    assert "聊天标题" not in out.getvalue(), f"session close printed: {out.getvalue().strip()[:200]}"
    print("  a closed session asks no manager API for a title")


if __name__ == "__main__":
    run_all((close_prints_nothing,))
