"""One bad message is logged and skipped; it does not drop the R1's connection.

Any exception from a message handler left process_message, and the connection loop treats that as
fatal: it closes the websocket and the question in flight is lost. Seen triggers: a listen message
without "state"; "listen stop" before the background init has built the ASR.

Run: services/.venv-xiaozhi/bin/python tests/test_message_errors.py
"""

import os, sys, json, asyncio

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import websockets.exceptions
from core.handle.textHandle import message_processor
from core.handle.textMessageProcessor import TextMessageProcessor


class _Logger:
    def __init__(self):
        self.errors = []

    def bind(self, **k):
        return self

    def debug(self, *a, **k):
        pass

    info = warning = debug

    def error(self, msg, *a, **k):
        self.errors.append(msg)


class _WS:
    async def send(self, m):
        pass


class _Conn:
    def __init__(self):
        self.logger = _Logger()
        self.websocket = _WS()
        self.asr = None  # background init not finished yet
        self.asr_audio = []
        self.client_listen_mode = "auto"
        self.client_voice_stop = False


def _send(conn, msg):
    asyncio.run(message_processor.process_message(conn, json.dumps(msg)))


def test_bad_messages_do_not_raise():
    for msg in ({"type": "listen"}, {"type": "listen", "state": "stop"}, {"type": "hello", "features": "x"}):
        conn = _Conn()
        try:
            _send(conn, msg)
        except Exception as e:
            raise AssertionError(f"{msg} raised {type(e).__name__}: {e}; the connection would close")
    print("  malformed or early messages are skipped, the connection stays")


def test_handler_error_is_logged():
    class _Boom:
        async def handle(self, conn, msg):
            raise KeyError("state")

    class _Reg:
        def get_handler(self, t):
            return _Boom()

    conn = _Conn()
    asyncio.run(TextMessageProcessor(_Reg()).process_message(conn, json.dumps({"type": "x"})))
    assert conn.logger.errors, "a failing handler must be logged"
    print("  a failing handler is logged")


def test_connection_closed_still_propagates():
    class _Closed:
        async def handle(self, conn, msg):
            raise websockets.exceptions.ConnectionClosedOK(None, None)

    class _Reg:
        def get_handler(self, t):
            return _Closed()

    try:
        asyncio.run(TextMessageProcessor(_Reg()).process_message(_Conn(), json.dumps({"type": "x"})))
    except websockets.exceptions.ConnectionClosed:
        print("  a closed socket still ends the session")
        return
    raise AssertionError("ConnectionClosed was swallowed")


if __name__ == "__main__":
    test_bad_messages_do_not_raise()
    test_handler_error_is_logged()
    test_connection_closed_still_propagates()
    print("ALL message_errors TESTS PASSED")
