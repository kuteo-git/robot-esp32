"""
r1_watchdog — nightly reboot of a PHICOMM R1, nothing else.

This cheap speaker degrades over long uptimes (its DLNA renderer's HTTP server starts answering only
intermittently), so a fresh boot each night at a quiet hour keeps it usable. Active recovery was tried
and removed: the renderer's flakiness is the device stalling, not a process that restarting can fix,
and killing the persistent player only made it worse. So this just reboots once a night.

Reboot goes over ADB (the adbd path; `svc power reboot` is SELinux-blocked). adb-over-TCP drops often,
so adbd is healed over the :8080 shell first and the reboot is retried across check cycles.

MULTIPLE SPEAKERS: each IP is handled independently. Configure via env R1_IPS="ip1,ip2,..." (or a
single R1_IP). Required — there is no default.
"""
import os
import time
import json
import asyncio
import subprocess

import websockets

from _logsetup import make_logger

R1_IPS = [ip.strip() for ip in os.environ.get(
    "R1_IPS", os.environ.get("R1_IP", "")).split(",") if ip.strip()]
CHECK_SEC = int(os.environ.get("R1_WATCHDOG_CHECK_SEC", "60"))
ADB = os.environ.get("ADB", "/Volumes/Data2/dev/android-sdk/platform-tools/adb")
# Scheduled nightly reboot. Hour is local; -1 disables it. A failed attempt (adb drops) retries on
# later check cycles up to the cap before giving up for the day.
REBOOT_HOUR = int(os.environ.get("R1_REBOOT_HOUR", "4"))
REBOOT_MAX_TRIES = int(os.environ.get("R1_REBOOT_MAX_TRIES", "5"))


log = make_logger("r1-watchdog")


def _adb(ip, *args, timeout=20):
    """Run one `adb` command against a speaker, reconnecting first (adb-over-TCP drops)."""
    try:
        subprocess.run([ADB, "connect", f"{ip}:5555"], capture_output=True, timeout=10)
        return subprocess.run([ADB, "-s", f"{ip}:5555", *args],
                              capture_output=True, text=True, timeout=timeout)
    except Exception as e:
        log(f"[{ip}] adb error: {e}")
        return None


def adb_online(ip):
    """True when adb-over-TCP can actually run a command on the speaker."""
    r = _adb(ip, "shell", "echo", "PONG", timeout=8)
    return r is not None and r.returncode == 0 and "PONG" in (r.stdout or "")


async def _shell(ip, cmd, drain=6):
    """Run a command over the player's :8080 system shell (used only to heal adbd)."""
    async with websockets.connect(f"ws://{ip}:8080", subprotocols=["v1"], open_timeout=6) as ws:
        await ws.send(json.dumps({"type": "shell", "type_id": "myshell", "shell": cmd}))
        try:
            await asyncio.wait_for(ws.recv(), drain)
        except Exception:
            pass


def heal_adb(ip):
    """Restore the ADB channel when it has drifted offline, by restarting adbd through the :8080 shell.
    Returns True if adb is usable afterwards."""
    if adb_online(ip):
        return True
    try:
        asyncio.run(_shell(ip, "stop adbd; start adbd", 4))
    except Exception as e:
        log(f"[{ip}] adb heal via :8080 failed: {e}")
        return False
    time.sleep(2)
    return adb_online(ip)


def reboot_device(ip, tries=3):
    """Reboot over ADB. adb-over-TCP is flaky, so heal adbd (over :8080) and retry a few times."""
    for i in range(tries):
        if not heal_adb(ip):
            log(f"[{ip}] ADB offline, can't reboot (try {i + 1}/{tries})")
            time.sleep(3)
            continue
        r = _adb(ip, "reboot")
        if r is not None and r.returncode == 0:
            return True
        time.sleep(3)
    return False


def due_for_reboot(now_hour, now_day, reboot_hour, last_day):
    """True when a scheduled nightly reboot is due: the clock is in the reboot hour and we have not
    already rebooted (or given up) today. reboot_hour < 0 disables the schedule."""
    return reboot_hour >= 0 and now_hour == reboot_hour and last_day != now_day


def ping_ok(ip):
    try:
        return subprocess.run(["ping", "-c1", "-t2", ip], capture_output=True).returncode == 0
    except Exception:
        return False


def main():
    if not R1_IPS:
        log("no speaker IPs configured — set R1_IPS=\"ip1,ip2,...\" (or R1_IP) and restart. Exiting.")
        return
    log(f"starting — speakers={R1_IPS}, nightly reboot at {REBOOT_HOUR:02d}:00 local (check={CHECK_SEC}s)")
    state = {ip: {"reboot_day": "", "reboot_tries": 0} for ip in R1_IPS}
    while True:
        time.sleep(CHECK_SEC)
        today = time.strftime("%Y-%m-%d")
        for ip in R1_IPS:
            st = state[ip]
            if not due_for_reboot(time.localtime().tm_hour, today, REBOOT_HOUR, st["reboot_day"]):
                continue
            if not ping_ok(ip):
                continue  # powered off / off the network — try again next cycle
            st["reboot_tries"] += 1
            log(f"[{ip}] nightly reboot (try {st['reboot_tries']}/{REBOOT_MAX_TRIES})")
            if reboot_device(ip):
                log(f"[{ip}] nightly reboot sent")
                st["reboot_day"] = today
                st["reboot_tries"] = 0
            elif st["reboot_tries"] >= REBOOT_MAX_TRIES:
                log(f"[{ip}] nightly reboot FAILED after {REBOOT_MAX_TRIES} tries — giving up today")
                st["reboot_day"] = today
                st["reboot_tries"] = 0


if __name__ == "__main__":
    main()
