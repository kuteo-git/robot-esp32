#!/bin/zsh
# R1 watchdog: nightly reboot of the PHICOMM R1 (keeps the flaky speaker fresh). Nothing else.
# Uses the conda 'xiaozhi' env (needs websockets, for healing adbd over the :8080 shell).
# Set R1_IP (or R1_IPS) to the speaker's LAN address; R1_REBOOT_HOUR (default 4) is the local hour.
cd "$(dirname "$0")"
PY="$(./_find_conda_env.sh xiaozhi)" || exit 1
exec "$PY" r1_watchdog.py
