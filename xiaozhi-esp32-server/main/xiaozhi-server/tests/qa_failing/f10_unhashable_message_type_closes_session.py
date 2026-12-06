"""F10: {"type": ["hello"]} (any unhashable "type") ends the whole session.

TextMessageProcessor.process_message does registry.get_handler(message_type) outside the handler's
try/except; a list or dict type raises TypeError (unhashable), the connection loop treats it as a
fatal "Connection error" and closes the websocket, dropping the question in flight. Every other odd
message (junk MCP payloads, non-string listen text, bad JSON) is skipped and the session lives.
Low: only a buggy client sends it; not new in the follow-up pass.

Run from the xiaozhi-server dir: python tests/qa_failing/f10_unhashable_message_type_closes_session.py
Exits non-zero while the bug exists.
"""
import os, sys, asyncio
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from qa_harness import *  # noqa


async def odd_type_is_skipped():
    async with QAServer(FakeLLM(lambda u, n, d: "Còn.")) as srv:
        dev = await srv.connect()
        await dev.send({"type": ["hello"]})
        await asyncio.sleep(0.5)
        assert not dev.closed, "the session was closed by one malformed message"
        await dev.close()


if __name__ == "__main__":
    run_all((odd_type_is_skipped,))
