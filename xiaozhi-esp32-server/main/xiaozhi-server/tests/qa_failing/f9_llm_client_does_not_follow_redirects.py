"""F9: the openai provider's own httpx.Client (6517f10) no longer follows redirects.

openai.OpenAI(...) builds its default client with follow_redirects=True; the provider now passes
its own httpx.Client (to trace the socket and turn keep-alive off) and httpx's default is
follow_redirects=False. A router that answers the chat URL with a 307/308 (a trailing-slash or
http->https rule, a moved base path) worked before and now fails every turn with an API error.

Expected: the stream is read from the redirect target. Actual today: an APIStatusError.
Run from the xiaozhi-server dir: python tests/qa_failing/f9_llm_client_does_not_follow_redirects.py
Exits non-zero while the bug exists.
"""
import json, os, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from core.providers.llm.openai.openai import LLMProvider


def chunk(text):
    d = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
         "choices": [{"index": 0, "delta": {"content": text}}]}
    return ("data: " + json.dumps(d) + "\n\n").encode()


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length", 0)))
        if self.path.startswith("/old"):
            self.send_response(307); self.send_header("location", "/v1/chat/completions")
            self.send_header("content-length", "0"); self.end_headers(); return
        body = chunk("Xin chào") + b"data: [DONE]\n\n"
        self.send_response(200); self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(body))); self.end_headers(); self.wfile.write(body)


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    llm = LLMProvider({"model_name": "m", "base_url": f"http://127.0.0.1:{srv.server_port}/old", "api_key": "k"})
    got = "".join(llm.response("s", [{"role": "user", "content": "x"}]))
    assert got == "Xin chào", got
    print("ok")


if __name__ == "__main__":
    main()
