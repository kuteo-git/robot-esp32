"""
r1_watchdog — keeps a PHICOMM R1's two independent servers alive.

Two things can die, independently:
  - The self-built Android app (info.dourok.voicebot.dev), which serves its control UI on :8088.
  - The Phicomm DLNA player (com.phicomm.speaker.player): a PERSISTENT system app whose Platinum UPnP
    MediaRenderer is what HA's media_player.r1 plays to. That renderer binds a DYNAMIC port (observed
    1438 / 1946 / 1066 / 1126 / 1598 across restarts), advertised over SSDP. HA rediscovers the port
    only on its slow periodic SSDP scan, so after a move media_player.r1 can sit 'unavailable' for
    minutes; when the renderer is healthy but HA is down, the watchdog pushes the live URL to HA (a
    pyscript service) for ~5s recovery.

Renderer health is "it answers an SSDP M-SEARCH for its UDN AND its description URL answers HTTP",
never a fixed-port probe. A hardcoded :1438 probe was the original bug: the port moves every restart,
so every check read "down", and the watchdog "recovered" a perfectly healthy renderer into the ground.

Recovery is the lightest touch that actually works, learned by measuring the device:
  - Renderer wedged/dead: kill ONLY the :DlnaPlayer child process over the :8080 system shell. The
    persistent main process respawns it on a fresh port within seconds, and HA rediscovers it by SSDP.
    NEVER `am force-stop` the player. It is a persistent system app; from the shell (uid shell, user
    build, SELinux) nothing can restart it afterwards short of a full reboot, so a force-stop turns a
    recoverable wedge into a dead speaker (and force-stopping the package also kills the :8080 shell).
  - App (:8088): `am force-stop; am start` over the :8080 shell (the dourok app has a launcher
    activity, so this is safe and ~4s), with an ADB fallback when :8080 is unreachable.
  - Last resort, only when the whole player process is gone: `adb reboot` (the adbd path works where
    `svc power reboot` is SELinux-blocked). Boot re-runs the player's BOOT_COMPLETED receiver.

MULTIPLE SPEAKERS: each IP is watched independently. Configure via env R1_IPS="ip1,ip2,..." (or a
single R1_IP). Required — there is no default.
"""
import os
import time
import json
import socket
import asyncio
import subprocess
import urllib.request
import urllib.error

import websockets

from _logsetup import make_logger

R1_IPS = [ip.strip() for ip in os.environ.get(
    "R1_IPS", os.environ.get("R1_IP", "")).split(",") if ip.strip()]
CHECK_SEC = int(os.environ.get("R1_WATCHDOG_CHECK_SEC", "30"))
COOLDOWN_SEC = int(os.environ.get("R1_WATCHDOG_COOLDOWN_SEC", "120"))  # after a restart, wait for the app to re-init
FAIL_THRESHOLD = int(os.environ.get("R1_WATCHDOG_FAILS", "2"))         # consecutive dead checks before recovering
# Self-built Android app package/activity (override via env if you renamed them).
APP_PACKAGE = os.environ.get("R1_APP_PACKAGE", "info.dourok.voicebot.dev")
APP_ACTIVITY = os.environ.get("R1_APP_ACTIVITY", "info.dourok.voicebot.MainActivity")
# The app serves its own control UI here, independent of the DLNA player's :8080 shell.
APP_HTTP_PORT = int(os.environ.get("R1_APP_HTTP_PORT", "8088"))
# The dourok app is NOT persistent and has a launcher activity, so force-stop + start is safe for it.
RECOVER_CMD = f"am force-stop {APP_PACKAGE}; am start -n {APP_PACKAGE}/{APP_ACTIVITY}"

# --- Phicomm DLNA / AirPlay renderer (com.phicomm.speaker.player) ---
ADB = os.environ.get("ADB", "/Volumes/Data2/dev/android-sdk/platform-tools/adb")
DLNA_PKG = os.environ.get("R1_DLNA_PACKAGE", "com.phicomm.speaker.player")
# The child process that owns the UPnP MediaRenderer. Killing just this (not the package) lets the
# persistent main process respawn it, so the :8080 shell and the rest of the player stay up.
DLNA_CHILD = os.environ.get("R1_DLNA_CHILD", "com.phicomm.speaker.player:DlnaPlayer")
DLNA_COOLDOWN_SEC = int(os.environ.get("R1_DLNA_COOLDOWN_SEC", "120"))
# The renderer's stable identity across its moving ports. Empty matches any MediaRenderer at the IP.
R1_UDN = os.environ.get("R1_UDN", "uuid:98bb993f2e2b")
SSDP_ST = "urn:schemas-upnp-org:device:MediaRenderer:1"

# --- HA recovery. dlna_dmr rediscovers the renderer's moving port only on its slow periodic SSDP
# scan. When the renderer is healthy but HA shows 'unavailable', push the live URL via the pyscript
# service r1_fix_dlna_url (entry url + reload) for ~5s recovery. All HA vars optional: with none set,
# the watchdog still keeps the device healthy and leaves HA to its own (slower) SSDP rediscovery.
HA_URL = os.environ.get("HA_URL", "").rstrip("/")
HA_TOKEN = os.environ.get("HA_TOKEN", "")
HA_ENTITY = os.environ.get("R1_HA_ENTITY", "media_player.r1")
HA_ENTRY_ID = os.environ.get("R1_HA_ENTRY_ID", "")
HA_PUSH_COOLDOWN = int(os.environ.get("R1_HA_PUSH_COOLDOWN", "120"))
# A single push recovers HA from a clean state in ~5s. Cap consecutive pushes so that if dlna_dmr is
# wedged (rare, from heavy port-churn, needs an HA restart) the watchdog does not reload it forever --
# it backs off and leaves HA's own SSDP scan and the reload-on-unavailable automation to take over.
HA_PUSH_MAX = int(os.environ.get("R1_HA_PUSH_MAX", "3"))


log = make_logger("r1-watchdog")


def _adb(ip, *args, timeout=20):
    """Run one `adb shell` command against a speaker, reconnecting first (adb-over-TCP drops)."""
    try:
        subprocess.run([ADB, "connect", f"{ip}:5555"], capture_output=True, timeout=10)
        return subprocess.run([ADB, "-s", f"{ip}:5555", "shell", *args],
                              capture_output=True, text=True, timeout=timeout)
    except Exception as e:
        log(f"[{ip}] adb error: {e}")
        return None


def _http_ok(url, timeout=4):
    """True when something answers HTTP at url (any status). A refused connection, timeout or an
    empty/broken reply is False. This is a liveness probe: a 4xx/5xx still proves the server is up."""
    try:
        urllib.request.urlopen(url, timeout=timeout).close()
        return True
    except urllib.error.HTTPError:
        return True
    except Exception:
        return False


def ssdp_locate(ip, udn="", st=SSDP_ST, timeout=4):
    """Return the live UPnP description URL the speaker is advertising, by SSDP M-SEARCH, or None.
    This is how HA finds the renderer too, so it is the signal that matters: a response proves the
    renderer's UPnP stack is alive AND reachable at whatever (moving) port it chose this run."""
    msg = "\r\n".join([
        "M-SEARCH * HTTP/1.1", "HOST: 239.255.255.250:1900", 'MAN: "ssdp:discover"',
        "MX: 2", f"ST: {st}", "", ""]).encode()
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
        s.settimeout(timeout)
        s.sendto(msg, ("239.255.255.250", 1900))
        end = time.time() + timeout
        while time.time() < end:
            try:
                data, addr = s.recvfrom(2048)
            except socket.timeout:
                break
            except Exception:
                break
            if addr[0] != ip:
                continue
            text = data.decode(errors="ignore")
            if udn and udn.encode() not in data:
                continue
            for line in text.split("\r\n"):
                if line.lower().startswith("location:"):
                    return line.split(":", 1)[1].strip()
    finally:
        s.close()
    return None


def renderer_ok(ip, udn=R1_UDN):
    """True when the UPnP MediaRenderer is both discoverable (SSDP) and serving its description. The
    port is dynamic, so it is discovered, not assumed; `ps` cannot tell a wedged renderer from a live
    one, and a fixed-port probe is wrong the moment the port moves."""
    url = ssdp_locate(ip, udn)
    return bool(url) and _http_ok(url)


def _ha_req(path, data=None):
    """One HA REST call (GET, or POST when data is given). Returns the body text, or None. The token
    travels only in the header and is never logged; HA_URL is a plain LAN address, not a secret."""
    if not (HA_URL and HA_TOKEN):
        return None
    req = urllib.request.Request(
        f"{HA_URL}{path}",
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Authorization": f"Bearer {HA_TOKEN}", "Content-Type": "application/json"},
        method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=6) as r:
            return r.read().decode()
    except Exception as e:
        log(f"HA request {path} failed: {e}")
        return None


def ha_state(entity):
    """media_player state from HA, or None when HA is unreachable/unconfigured."""
    body = _ha_req(f"/api/states/{entity}")
    try:
        return json.loads(body).get("state") if body else None
    except Exception:
        return None


def ha_push_dlna_url(entry_id, url):
    """Point the dlna_dmr entry at the live description URL and reload it (pyscript r1_fix_dlna_url)."""
    _ha_req("/api/services/pyscript/r1_fix_dlna_url", {"entry_id": entry_id, "url": url})


def adb_online(ip):
    """True when adb-over-TCP can actually run a command on the speaker."""
    r = _adb(ip, "echo", "PONG", timeout=8)
    return r is not None and r.returncode == 0 and "PONG" in (r.stdout or "")


def heal_adb(ip):
    """Restore the ADB channel when it has drifted offline but the :8080 shell still answers, by
    restarting adbd through that shell. ADB is only needed for the reboot last resort. Returns True
    if adb is usable afterwards."""
    if adb_online(ip):
        return True
    try:
        asyncio.run(_shell(ip, "stop adbd; start adbd", 4))
    except Exception as e:
        log(f"[{ip}] adb heal via :8080 failed: {e}")
        return False
    time.sleep(2)
    return adb_online(ip)


def ping_ok(ip):
    try:
        return subprocess.run(["ping", "-c1", "-t2", ip], capture_output=True).returncode == 0
    except Exception:
        return False


async def _shell(ip, cmd, drain=6):
    async with websockets.connect(f"ws://{ip}:8080", subprotocols=["v1"], open_timeout=6) as ws:
        await ws.send(json.dumps({"type": "shell", "type_id": "myshell", "shell": cmd}))
        out, end = [], asyncio.get_event_loop().time() + drain
        while asyncio.get_event_loop().time() < end:
            try:
                m = await asyncio.wait_for(ws.recv(), end - asyncio.get_event_loop().time())
            except Exception:
                break
            try:
                out.append(json.loads(m).get("data", ""))
            except Exception:
                out.append(str(m))
        return "\n".join(out)


def dlna_main_alive(ip):
    """True when the player's persistent MAIN process is running (the one that owns :8080 and respawns
    the :DlnaPlayer child). If it is up, a wedged renderer is fixed by killing the child; if it is gone,
    only a reboot brings the persistent app back."""
    # `grep -v ':'` drops the child processes (…:DlnaPlayer, …:NetPlayer), leaving only the main one.
    try:
        out = asyncio.run(_shell(ip, f"ps | grep {DLNA_PKG} | grep -v ':' | grep -v grep", 4))
    except Exception:
        return False
    return any(DLNA_PKG in ln and ":" not in ln and "grep" not in ln for ln in (out or "").splitlines())


def restart_dlna_child(ip):
    """Kill ONLY the :DlnaPlayer child over the :8080 shell; the persistent main process respawns it on
    a fresh port, and HA rediscovers that port by SSDP. Deliberately not `am force-stop`: see module
    docstring. Returns True when a child pid was found and signalled."""
    try:
        line = asyncio.run(_shell(ip, f"ps | grep '{DLNA_CHILD}' | grep -v grep", 4))
    except Exception as e:
        log(f"[{ip}] :8080 shell unreachable for DLNA restart: {e}")
        return False
    pid = None
    for tok in (line or "").split():
        if tok.isdigit():
            pid = tok
            break
    if not pid:
        log(f"[{ip}] no :DlnaPlayer child found to restart")
        return False
    try:
        asyncio.run(_shell(ip, f"kill {pid}", 3))
    except Exception as e:
        log(f"[{ip}] kill :DlnaPlayer failed: {e}")
        return False
    return True


def reboot_device(ip):
    """Last resort: reboot over ADB (adbd path; `svc power reboot` is SELinux-blocked). Boot re-runs the
    player's BOOT_COMPLETED receiver and brings the persistent renderer back."""
    if not heal_adb(ip):
        log(f"[{ip}] ADB offline and :8080 unreachable -> cannot reboot")
        return False
    r = _adb(ip, "reboot")
    return r is not None and r.returncode == 0


def app_alive(ip):
    """The app serves its control UI on :8088, independent of the DLNA player's :8080 shell. A reply
    means the app is up AND responsive."""
    return _http_ok(f"http://{ip}:{APP_HTTP_PORT}/")


async def _send_recover(ip):
    """Deliver the app-restart command over the :8080 shell. Returns True once connected and sent."""
    async with websockets.connect(f"ws://{ip}:8080", subprotocols=["v1"], open_timeout=6) as ws:
        await ws.send(json.dumps({"type": "shell", "type_id": "myshell", "shell": RECOVER_CMD}))
        try:
            await asyncio.wait_for(ws.recv(), 5)
        except Exception:
            pass
        return True


def recover_app(ip):
    """Restart the dourok app. Prefer the :8080 shell (fast). When it is unreachable, fall back to ADB,
    healing the ADB channel first."""
    try:
        if asyncio.run(_send_recover(ip)):
            return True
    except Exception as e:
        log(f"[{ip}] app restart via :8080 unreachable ({e}) -> ADB fallback")
    if not heal_adb(ip):
        log(f"[{ip}] ADB offline and :8080 unreachable -> cannot restart app")
        return False
    _adb(ip, "am", "force-stop", APP_PACKAGE)
    r = _adb(ip, "am", "start", "-n", f"{APP_PACKAGE}/{APP_ACTIVITY}")
    ok = r is not None and r.returncode == 0
    log(f"[{ip}] app restart via ADB {'OK' if ok else 'FAILED'}")
    return ok


def main():
    if not R1_IPS:
        log("no speaker IPs configured — set R1_IPS=\"ip1,ip2,...\" (or R1_IP) and restart. Exiting.")
        return
    log(f"starting — speakers={R1_IPS}, check={CHECK_SEC}s, cooldown={COOLDOWN_SEC}s, threshold={FAIL_THRESHOLD}")
    now0 = time.time()
    # per-speaker state; initial grace = cooldown (avoid acting during boot/recovery)
    state = {ip: {"fails": 0, "last_recover": now0, "dlna_fails": 0, "dlna_recover": 0.0,
                  "ha_push": 0.0, "ha_pushes": 0} for ip in R1_IPS}
    log(f"initial grace {COOLDOWN_SEC}s before watching")
    while True:
        time.sleep(CHECK_SEC)
        for ip in R1_IPS:
            st = state[ip]
            if time.time() - st["last_recover"] < COOLDOWN_SEC:
                continue  # just recovered this one -> wait out the cooldown

            if not ping_ok(ip):
                if st["fails"]:
                    log(f"[{ip}] no ping (power/wifi down?) — can't recover, waiting")
                st["fails"] = 0
                continue

            # --- Phicomm DLNA renderer watch. Health is SSDP discoverability, not a fixed port. HA
            # rediscovers the renderer's (moving) port by SSDP itself, so we only keep the device alive.
            if time.time() - st["dlna_recover"] >= DLNA_COOLDOWN_SEC:
                url = ssdp_locate(ip, R1_UDN)
                if url and _http_ok(url):
                    if st["dlna_fails"]:
                        log(f"[{ip}] DLNA renderer back — resetting counter")
                        st["dlna_fails"] = 0
                    # Device is healthy. HA only rediscovers the moving port on its slow SSDP scan, so
                    # if HA is still down, point it at the live URL now (idempotent, rate-limited, capped).
                    if HA_ENTRY_ID and time.time() - st["ha_push"] >= HA_PUSH_COOLDOWN:
                        if ha_state(HA_ENTITY) in (None, "unavailable", "unknown"):
                            if st["ha_pushes"] < HA_PUSH_MAX:
                                log(f"[{ip}] renderer healthy at {url} but {HA_ENTITY} down — pushing url to HA")
                                ha_push_dlna_url(HA_ENTRY_ID, url)
                                st["ha_pushes"] += 1
                            st["ha_push"] = time.time()
                        else:
                            st["ha_pushes"] = 0
                else:
                    st["dlna_fails"] += 1
                    log(f"[{ip}] DLNA renderer not answering SSDP — {st['dlna_fails']}/{FAIL_THRESHOLD}")
                    if st["dlna_fails"] >= FAIL_THRESHOLD:
                        if dlna_main_alive(ip):
                            log(f"[{ip}] => RESTARTING :DlnaPlayer child over :8080 (kill child only)")
                            ok = restart_dlna_child(ip)
                            log(f"[{ip}] DLNA child restart {'sent' if ok else 'FAILED'}")
                        else:
                            log(f"[{ip}] player main process gone => REBOOTING over ADB (last resort)")
                            ok = reboot_device(ip)
                            log(f"[{ip}] reboot {'sent' if ok else 'FAILED'}")
                        st["dlna_recover"] = time.time()
                        st["dlna_fails"] = 0

            if app_alive(ip):
                if st["fails"]:
                    log(f"[{ip}] app is back — resetting counter")
                st["fails"] = 0
                continue

            # ping OK but the app's :8088 is not answering -> suspected crash/hang
            st["fails"] += 1
            log(f"[{ip}] app not answering :{APP_HTTP_PORT} (ping OK) — {st['fails']}/{FAIL_THRESHOLD}")
            if st["fails"] >= FAIL_THRESHOLD:
                log(f"[{ip}] => RESTARTING APP (:8080 shell, ADB fallback)")
                ok = recover_app(ip)
                log(f"[{ip}] app restart sent" if ok else f"[{ip}] RESTART FAILED")
                st["last_recover"] = time.time()
                st["fails"] = 0


if __name__ == "__main__":
    main()
