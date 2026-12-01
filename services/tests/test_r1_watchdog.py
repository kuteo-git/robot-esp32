"""r1_watchdog's renderer health follows SSDP discoverability, not a fixed port, and recovery never
force-stops the persistent DLNA package.

Both are the whole fix. The Phicomm renderer binds a DYNAMIC port, so the old fixed-:1438 probe read
"down" forever and the watchdog 'recovered' a healthy renderer by force-stopping it -- which, for a
persistent system app the shell cannot restart, killed the speaker until a reboot.

Run: services/.venv-xiaozhi/bin/python -m pytest services/tests/test_r1_watchdog.py
"""
import http.server
import os
import re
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


def test_http_ok_treats_any_answer_as_alive():
    # A server that answers 404 is still up; liveness is "the socket replied", not "replied 2xx".
    srv, port = _serve(status=404)
    try:
        assert wd._http_ok(f"http://127.0.0.1:{port}/") is True
    finally:
        srv.shutdown()
    assert wd._http_ok(f"http://127.0.0.1:{_closed_port()}/") is False


def test_renderer_ok_needs_ssdp_then_http(monkeypatch):
    # Healthy: SSDP yields a location that answers HTTP.
    srv, port = _serve()
    try:
        monkeypatch.setattr(wd, "ssdp_locate", lambda ip, udn=wd.R1_UDN: f"http://127.0.0.1:{port}/")
        assert wd.renderer_ok("127.0.0.1") is True
    finally:
        srv.shutdown()
    # Discoverable but not serving (port moved out from under the advertised location) -> not ok.
    dead = _closed_port()
    monkeypatch.setattr(wd, "ssdp_locate", lambda ip, udn=wd.R1_UDN: f"http://127.0.0.1:{dead}/")
    assert wd.renderer_ok("127.0.0.1") is False
    # Not discoverable at all (SSDP silent) -> not ok, and no fixed port is assumed.
    monkeypatch.setattr(wd, "ssdp_locate", lambda ip, udn=wd.R1_UDN: None)
    assert wd.renderer_ok("127.0.0.1") is False


def test_dlna_recovery_never_force_stops_the_persistent_package():
    # Force-stopping com.phicomm.speaker.player is the bug that killed the speaker: the shell cannot
    # restart a persistent system app afterwards. The renderer is recovered by killing only its child.
    src = open(os.path.join(os.path.dirname(__file__), "..", "r1_watchdog.py")).read()
    # Strip comments/docstrings so only executable code is scanned.
    code = re.sub(r"#.*", "", src)
    code = re.sub(r'"""(?:.|\n)*?"""', "", code)
    # Every actual `am force-stop` command must target the dourok app (APP_PACKAGE); none may name the
    # DLNA package or its process, by variable or by literal name.
    targets = re.findall(r"force-stop[\"'\s,]+([A-Za-z_][\w.]*)", code)
    assert targets, "expected at least the dourok app force-stop"
    for target in targets:
        assert target == "APP_PACKAGE", f"force-stop must target the dourok app, not {target!r}"
    # The DLNA recovery path kills the child process, not the package.
    assert "restart_dlna_child" in code and "kill " in code


def test_due_for_reboot_fires_once_in_the_hour():
    # In the reboot hour, not yet done today -> due.
    assert wd.due_for_reboot(4, "2026-12-02", 4, "") is True
    assert wd.due_for_reboot(4, "2026-12-02", 4, "2026-12-01") is True
    # Already rebooted today -> not again, even still in the hour.
    assert wd.due_for_reboot(4, "2026-12-02", 4, "2026-12-02") is False
    # Wrong hour -> not due.
    assert wd.due_for_reboot(3, "2026-12-02", 4, "") is False
    assert wd.due_for_reboot(5, "2026-12-02", 4, "") is False
    # Disabled.
    assert wd.due_for_reboot(4, "2026-12-02", -1, "") is False


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
