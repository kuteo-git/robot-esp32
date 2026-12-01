"""
r1_watchdog — auto-recovers a PHICOMM R1 when either of its two independent servers crashes/hangs.

Two things can die, and they fail independently:
  - The self-built Android app (info.dourok.voicebot.dev), which serves its control UI on :8088.
  - The Phicomm DLNA player (com.phicomm.speaker.player), the UPnP MediaRenderer HA's
    media_player.r1 uses, which ALSO serves the :8080 shell this watchdog recovers over.

Liveness is probed on the PORT each one owns, never via `ps`: a process can linger in `ps` while its
server is wedged (the renderer sat dead for ~15h that way while `ps` showed it alive, and HA's
media_player.r1 stayed 'unavailable' the whole time). The app is up when :8088 answers HTTP; the
renderer is up when :<DLNA_HTTP_PORT> answers HTTP.

Recovery:
  - App: `am force-stop; am start` over the :8080 shell, falling back to ADB when :8080 is also down
    (that fallback is why a dead player no longer loops 'RESTART FAILED').
  - Renderer: force-stop + `am startservice .../.EchoService` over ADB (force-stopping the player
    kills the :8080 shell, so recovery can't use it). heal_adb() keeps the ADB channel alive.
  (No device reboot: the uid=system shell is blocked by SELinux from reboot/setprop.)

MULTIPLE SPEAKERS: each IP is watched independently. Configure via env R1_IPS="ip1,ip2,..." (or a
single R1_IP). Required — there is no default.
"""
import os
import time
import json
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
# Device reboot is blocked (uid=system, SELinux). Restart the app via `am` (verified, ~4s recovery).
RECOVER_CMD = f"am force-stop {APP_PACKAGE}; am start -n {APP_PACKAGE}/{APP_ACTIVITY}"

# --- Phicomm DLNA / AirPlay renderer recovery (com.phicomm.speaker.player) ---
# Its DLNA thread dies with a ConcurrentModificationException (dropbox: system_app_crash) and the
# whole player can go down. That player ALSO serves the :8080 shell, so when it dies :8080 dies with
# it -- recovery here therefore goes over ADB from this host, not the :8080 shell. Restarting it with
# `am startservice ...EchoService` brings the Dlna/AirPlay/Net services AND :8080 back (verified on R1).
ADB = os.environ.get("ADB", "/Volumes/Data2/dev/android-sdk/platform-tools/adb")
DLNA_PKG = os.environ.get("R1_DLNA_PACKAGE", "com.phicomm.speaker.player")
DLNA_COOLDOWN_SEC = int(os.environ.get("R1_DLNA_COOLDOWN_SEC", "120"))
# HA's media_player.r1 (dlna_dmr) reaches the UPnP MediaRenderer here (Platinum UPnP stack). A wedged
# renderer stops answering on this port while its process can still show in `ps`.
DLNA_HTTP_PORT = int(os.environ.get("R1_DLNA_HTTP_PORT", "1438"))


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


def renderer_down(ip):
    """True when the UPnP MediaRenderer (what HA's media_player.r1 uses) is not answering. This is
    the real signal; `ps` cannot tell a wedged renderer (process alive, port dead) from a healthy one."""
    return not _http_ok(f"http://{ip}:{DLNA_HTTP_PORT}/")


def adb_online(ip):
    """True when adb-over-TCP can actually run a command on the speaker."""
    r = _adb(ip, "echo", "PONG", timeout=8)
    return r is not None and r.returncode == 0 and "PONG" in (r.stdout or "")


def heal_adb(ip):
    """Restore the ADB channel when it has drifted offline but the :8080 shell still answers, by
    restarting adbd through that shell. ADB is the only recovery path once :8080 itself dies, so it
    must be kept alive. Returns True if adb is usable afterwards."""
    if adb_online(ip):
        return True
    try:
        asyncio.run(_shell(ip, "stop adbd; start adbd", 4))
    except Exception as e:
        log(f"[{ip}] adb heal via :8080 failed: {e}")
        return False
    time.sleep(2)
    return adb_online(ip)


def recover_dlna(ip):
    """Restart the Phicomm DLNA player over ADB. force-stop clears a wedged renderer (process alive
    but port dead); EchoService then brings the Dlna/AirPlay/Net services and the :8080 shell back.
    Goes over ADB because force-stopping the player would kill the :8080 shell it serves."""
    if not heal_adb(ip):
        log(f"[{ip}] ADB offline and :8080 unreachable -> cannot restart DLNA renderer")
        return False
    _adb(ip, "am", "force-stop", DLNA_PKG)
    time.sleep(2)
    r = _adb(ip, "am", "startservice", "-n", f"{DLNA_PKG}/.EchoService")
    return r is not None and r.returncode == 0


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


def app_alive(ip):
    """The app serves its control UI on :8088, independent of the DLNA player's :8080 shell. A reply
    means the app is up AND responsive. `ps` over :8080 reported a healthy app as dead whenever that
    shell's owner (the DLNA player) had itself died."""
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
    """Restart the app. Prefer the :8080 shell (fast, ~4s). When it is unreachable because the DLNA
    player that serves :8080 is also down, fall back to ADB, healing the ADB channel first. This is
    the case that used to loop 'RESTART FAILED' forever."""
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
    state = {ip: {"fails": 0, "last_recover": now0, "dlna_fails": 0, "dlna_recover": 0.0} for ip in R1_IPS}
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

            # --- Phicomm DLNA renderer watch. Probe the UPnP port HA uses (not `ps`), so a wedged
            # renderer is caught. Recover over ADB because force-stopping the player kills :8080.
            if time.time() - st["dlna_recover"] >= DLNA_COOLDOWN_SEC:
                if renderer_down(ip):
                    st["dlna_fails"] += 1
                    log(f"[{ip}] DLNA renderer not answering :{DLNA_HTTP_PORT} — {st['dlna_fails']}/{FAIL_THRESHOLD}")
                    if st["dlna_fails"] >= FAIL_THRESHOLD:
                        log(f"[{ip}] => RESTARTING DLNA renderer {DLNA_PKG} over ADB (force-stop + EchoService)")
                        ok = recover_dlna(ip)
                        log(f"[{ip}] DLNA restart {'sent' if ok else 'FAILED'}")
                        st["dlna_recover"] = time.time()
                        st["dlna_fails"] = 0
                elif st["dlna_fails"]:
                    log(f"[{ip}] DLNA renderer back — resetting counter")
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
