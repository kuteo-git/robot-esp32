"""An interrupted turn hangs up its LLM request at once, even while the router has not answered.

The stream was read on a daemon thread that only noticed the abort after the next chunk, so a
stalled request (OmniRoute queueing it, or a provider pausing mid-answer) stayed open until the
45 s read timeout. The test watches the server side: the connection must be closed within 2 s of
the turn being abandoned.

Run: services/.venv-xiaozhi/bin/python tests/test_llm_hang_up.py
"""
import os, sys, socket, threading, time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.connection import _abortable_stream
from core.providers.llm.openai.openai import LLMProvider

CHUNK = b'data: {"id":"x","object":"chat.completion.chunk","created":0,"model":"m","choices":[{"index":0,"delta":{"content":"Xin "}}]}\n\n'


def _stalling_server(send_first_chunk):
    """Accepts one request, optionally answers one chunk, then stalls. Reports when the client hangs up."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    hung_up = threading.Event()

    def serve():
        conn, _ = sock.accept()
        conn.recv(65536)
        if send_first_chunk:
            conn.sendall(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n"
                         + hex(len(CHUNK))[2:].encode() + b"\r\n" + CHUNK + b"\r\n")
        conn.settimeout(30)
        try:
            while conn.recv(65536):
                pass
        except OSError:
            pass
        hung_up.set()

    threading.Thread(target=serve, daemon=True).start()
    return sock, f"http://127.0.0.1:{sock.getsockname()[1]}/v1", hung_up


def _abandon_after(seconds, llm_call):
    stop = threading.Event()
    threading.Timer(seconds, stop.set).start()
    got = list(_abortable_stream(llm_call, stop.is_set))
    return stop, got


def _check(send_first_chunk, label):
    sock, url, hung_up = _stalling_server(send_first_chunk)
    llm = LLMProvider({"model_name": "m", "base_url": url, "api_key": "k"})
    stop, got = _abandon_after(0.5, llm.response_with_functions("s", [{"role": "user", "content": "x"}], functions=None))
    abandoned_at = time.monotonic()
    assert hung_up.wait(2), f"{label}: the request was still open 2 s after the turn was abandoned"
    print(f"  {label}: hung up {time.monotonic() - abandoned_at:.2f}s after the abort (got {len(got)} chunks)")
    sock.close()


def test_hang_up_before_the_router_answers():
    _check(False, "stalled before headers")


def test_hang_up_mid_stream():
    _check(True, "stalled mid-stream")


if __name__ == "__main__":
    test_hang_up_before_the_router_answers()
    test_hang_up_mid_stream()
    print("ALL llm_hang_up TESTS PASSED")
