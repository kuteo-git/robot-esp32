#!/bin/zsh
# Start the whole robot server.
#
# Every service is a launchd agent (~/Library/LaunchAgents/com.user.robot-*.plist),
# so starting it means bootstrapping the agent back into the user domain -- NOT nohup'ing the
# run_*.sh script, which just races launchd and dies with "address already in use".
BASE="$(cd "$(dirname "$0")" && pwd)"
DOMAIN="gui/$(id -u)"
mkdir -p "$BASE/logs"

# launchd throttles an agent with no ProcessType below anything started from a terminal or an app.
# With ten busy processes on the Mac, a spoken answer took 11 to 17 s or never came; marked
# Interactive it took 1.1 s, as on an idle Mac (2026-12-07, services/bench_voice_path.py).
# OmniRoute is not ours but every answer goes through it; it takes effect at its next start.
VOICE_PATH=(com.user.robot-stt com.user.robot-vieneu com.user.robot-xiaozhi com.luke.omniroute)
for label in $VOICE_PATH; do
  f=~/Library/LaunchAgents/$label.plist
  [[ -e "$f" ]] || continue
  /usr/libexec/PlistBuddy -c "Set :ProcessType Interactive" "$f" 2>/dev/null ||
    /usr/libexec/PlistBuddy -c "Add :ProcessType string Interactive" "$f"
done

for f in ~/Library/LaunchAgents/com.user.robot-*.plist; do
  [[ -e "$f" ]] || continue
  label=$(/usr/libexec/PlistBuddy -c "Print :Label" "$f" 2>/dev/null) || continue
  launchctl bootstrap "$DOMAIN" "$f" 2>/dev/null && echo "started $label"
done

# A checkout set up by hand (SETUP.md) has no STT agent: start STT here. With the agent, launchd
# owns it, and its port stays closed while the model loads, so checking the port would start a
# second copy.
if [[ ! -e ~/Library/LaunchAgents/com.user.robot-stt.plist ]] && ! lsof -nP -tiTCP:8001 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Starting STT :8001 ..."
  nohup "$BASE/services/run_stt.sh" > "$BASE/logs/stt.log" 2>&1 &
fi

sleep 2
echo "Đã khởi động. Xem log trong thư mục logs/. Đợi ~20s cho model nạp xong."
