#!/bin/zsh
# R1 watchdog: keeps the self-built app (:8088) and the Phicomm DLNA renderer alive on a PHICOMM R1.
# Uses the conda 'xiaozhi' env (needs websockets). Set R1_IP (or R1_IPS) to the speaker's LAN address.
cd "$(dirname "$0")"

# Optional HA recovery: when the renderer moves to a new dynamic port and media_player.r1 goes
# 'unavailable', the watchdog pushes the live URL to HA (pyscript service r1_fix_dlna_url). HA_URL and
# HA_TOKEN come from the user's HA secrets, sourced at runtime and never committed. Without this file
# the watchdog still keeps the device healthy and leaves HA to its own (slower) SSDP rediscovery.
if [[ -f "$HOME/.claude/.ha-secrets" ]]; then
  set -a; . "$HOME/.claude/.ha-secrets"; set +a
fi
export R1_HA_ENTITY="${R1_HA_ENTITY:-media_player.r1}"
export R1_HA_ENTRY_ID="${R1_HA_ENTRY_ID:-01KW0HKSPVJEKJ3ZZ8Z4EGSKKB}"
export R1_UDN="${R1_UDN:-uuid:98bb993f2e2b}"

PY="$(./_find_conda_env.sh xiaozhi)" || exit 1
exec "$PY" r1_watchdog.py
