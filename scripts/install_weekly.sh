#!/bin/zsh
# Install (or remove) the weekly run as a macOS LaunchAgent.
#
#   scripts/install_weekly.sh             # check every hour and at login
#   scripts/install_weekly.sh --uninstall
#
# launchd calls scripts/weekly_run.sh hourly; the script itself decides
# whether a run is due (no list since the most recent Friday 18:00) and only
# runs on mains power. So the week's run happens at the first check after
# Friday 18:00 when the Mac is awake and plugged in.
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
  <key>StartInterval</key><integer>3600</integer>
  <key>RunAtLoad</key><true/>
  <key>StandardOutPath</key><string>/tmp/$LABEL.out.log</string>
  <key>StandardErrorPath</key><string>/tmp/$LABEL.err.log</string>
</dict>
</plist>
EOF

launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
launchctl bootstrap "$DOMAIN" "$PLIST"
echo "Installed $LABEL: checks hourly and at login; runs once a week (after Fri 18:00, on mains power)"
echo "Run it now with:  launchctl kickstart $DOMAIN/$LABEL"
