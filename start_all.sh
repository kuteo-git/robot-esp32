#!/bin/zsh
# Start the whole robot server.
#
# Every service is a launchd agent (~/Library/LaunchAgents/com.user.robot-*.plist),
# so starting it means bootstrapping the agent back into the user domain -- NOT nohup'ing the
# run_*.sh script, which just races launchd and dies with "address already in use".
BASE="$(cd "$(dirname "$0")" && pwd)"
DOMAIN="gui/$(id -u)"
mkdir -p "$BASE/logs"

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
