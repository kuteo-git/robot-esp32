"""r1_watchdog liveness is decided by whether the port answers, not by whether a process shows in
`ps`. That distinction is the whole fix: the Phicomm renderer sat wedged (process alive, UPnP port
dead) for ~15h while HA's media_player.r1 read 'unavailable', and the old `ps` probe called it
healthy the entire time.

Run: services/.venv-xiaozhi/bin/python -m pytest services/tests/test_r1_watchdog.py
"""
import http.server
import os
import socket
import sys
import threading

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import r1_watchdog as wd  # noqa: E402


class _Handler(http.server.BaseHTTPRequestHandler):
    status = 200

    def do_GET(self):
        self.send_response(self.status)
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *a):
        pass


def _serve(status=200):
    _Handler.status = status
    srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def _closed_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_app_alive_follows_port_not_process(monkeypatch):
    srv, port = _serve()
    try:
        monkeypatch.setattr(wd, "APP_HTTP_PORT", port)
        assert wd.app_alive("127.0.0.1") is True
        monkeypatch.setattr(wd, "APP_HTTP_PORT", _closed_port())
        assert wd.app_alive("127.0.0.1") is False
    finally:
        srv.shutdown()


def test_renderer_down_follows_port_not_process(monkeypatch):
    srv, port = _serve()
    try:
        monkeypatch.setattr(wd, "DLNA_HTTP_PORT", port)
        assert wd.renderer_down("127.0.0.1") is False
        monkeypatch.setattr(wd, "DLNA_HTTP_PORT", _closed_port())
        assert wd.renderer_down("127.0.0.1") is True
    finally:
        srv.shutdown()


def test_http_ok_treats_any_answer_as_alive():
    # A server that answers 404 is still up; liveness is "the socket replied", not "replied 2xx".
    srv, port = _serve(status=404)
    try:
        assert wd._http_ok(f"http://127.0.0.1:{port}/") is True
    finally:
        srv.shutdown()
    assert wd._http_ok(f"http://127.0.0.1:{_closed_port()}/") is False


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
