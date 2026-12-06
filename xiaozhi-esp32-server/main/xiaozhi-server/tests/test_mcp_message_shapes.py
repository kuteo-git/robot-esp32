"""A malformed `mcp` message from a device is logged, never an unhandled task error.

handle_mcp_message runs as a fire-and-forget task, so anything it raises surfaced only as
"Task exception was never retrieved" at garbage collection. Shapes a buggy or hostile client can
send: a string payload, an id that is not a number, a result that is not an object, a message
from a device that never announced MCP.

Run: services/.venv-xiaozhi/bin/python tests/test_mcp_message_shapes.py
"""
import asyncio, gc, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qa_harness import *  # noqa

SHAPES = [
    "a string",
    {"jsonrpc": "2.0", "id": "abc", "result": {}},
    {"jsonrpc": "2.0", "id": 1, "result": "not an object"},
    {"jsonrpc": "2.0", "id": 2, "result": "not an object"},
    {"jsonrpc": "2.0", "id": 2, "result": {"tools": "nope"}},
    {"jsonrpc": "2.0", "id": 2, "result": {"tools": [None, 3, {"name": None}]}},
    {"jsonrpc": "2.0", "id": 99, "error": "boom"},
    {"jsonrpc": "2.0", "method": None},
    [],
]


async def malformed_mcp_messages_raise_nothing():
    errors = []
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(lambda l, ctx: errors.append(ctx.get("exception") or ctx.get("message")))
    async with QAServer(FakeLLM(lambda u, n, d: "Vẫn nghe.")) as srv:
        for features in ({"mcp": True}, {}):
            dev = await srv.connect(hello={"type": "hello", "version": 1, "transport": "websocket",
                                           "features": features,
                                           "audio_params": {"format": "opus", "sample_rate": 16000,
                                                            "channels": 1, "frame_duration": 60}})
            for payload in SHAPES:
                await dev.send({"type": "mcp", "payload": payload})
            await asyncio.sleep(1.5)
            gc.collect()
            await asyncio.sleep(0.1)
            assert not errors, f"features={features}: unhandled errors {errors}"
            await dev.say("còn đó không")
            await dev.until_tts_stop()
            assert "Vẫn nghe" in dev.texts_spoken(), dev.brief()
            await dev.close()
    print("  malformed mcp messages are logged, the session keeps answering")


if __name__ == "__main__":
    run_all((malformed_mcp_messages_raise_nothing,))
