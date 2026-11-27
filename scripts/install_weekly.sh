#!/bin/zsh
# Install (or remove) the weekly run as a macOS LaunchAgent.
#
#   scripts/install_weekly.sh            # Fridays at 18:00
#   scripts/install_weekly.sh 6 9 30     # weekday (0=Sun..6=Sat), hour, minute
#   scripts/install_weekly.sh --uninstall
#
# If the Mac is asleep at that time, launchd runs the job when it next wakes.
# It can't run while the Mac is shut down.
set -euo pipefail

LABEL="com.discogs-ml.weekly"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
REPO="${0:A:h:h}"
DOMAIN="gui/$(id -u)"

if [[ "${1:-}" == "--uninstall" ]]; then
  launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
  rm -f "$PLIST"
  echo "Removed $LABEL"
  exit 0
fi

WEEKDAY="${1:-5}"  # Friday
HOUR="${2:-18}"
MINUTE="${3:-0}"
chmod +x "$REPO/scripts/weekly_run.sh"
mkdir -p "$HOME/Library/LaunchAgents"

cat >"$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array><string>$REPO/scripts/weekly_run.sh</string></array>
  <key>WorkingDirectory</key><string>$REPO</string>
  <key>StartCalendarInterval</key>
  <dict>
    <key>Weekday</key><integer>$WEEKDAY</integer>
    <key>Hour</key><integer>$HOUR</integer>
    <key>Minute</key><integer>$MINUTE</integer>
  </dict>
  <key>StandardOutPath</key><string>/tmp/$LABEL.out.log</string>
  <key>StandardErrorPath</key><string>/tmp/$LABEL.err.log</string>
</dict>
</plist>
EOF

launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
launchctl bootstrap "$DOMAIN" "$PLIST"
echo "Installed $LABEL: weekday $WEEKDAY at $(printf '%02d:%02d' "$HOUR" "$MINUTE")"
echo "Run it now with:  launchctl kickstart $DOMAIN/$LABEL"
