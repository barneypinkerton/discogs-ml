#!/bin/zsh
# One unattended weekly run: refresh the profile, rebuild the pool and picks,
# audio-rank, and leave a review list in exports/review/. Scheduled by
# scripts/install_weekly.sh; safe to run by hand too.
set -uo pipefail

REPO="${0:A:h:h}"
cd "$REPO" || exit 1

# launchd starts jobs with a bare PATH; yt-dlp needs ffmpeg and Deno (Homebrew).
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
PY="$REPO/.venv/bin/python"

DATA_ROOT="$("$PY" -c 'import sys; sys.path.insert(0, "src"); from discogs_recommender.config import load_config; print(load_config().paths.data_root)')" || exit 1
TODAY="$(date +%F)"
LOG_DIR="$DATA_ROOT/logs/$TODAY"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/weekly.log"
REVIEW="$DATA_ROOT/exports/review/review_$TODAY.md"

notify() {  # title, message
  /usr/bin/osascript -e "display notification \"$2\" with title \"$1\" sound name \"Glass\"" >/dev/null 2>&1 || true
}

echo "=== weekly run $(date) ===" >>"$LOG"
# --force rebuilds every stage: sync_profile re-reads the wantlist (so keepers
# drop out), discover/score draw a fresh pool. Saved preferences come from
# config/default.yaml since the run is non-interactive.
"$PY" main.py --through audio_rank --force --no-interactive >>"$LOG" 2>&1
status=$?

if [[ $status -eq 0 && -f "$REVIEW" ]]; then
  count=$(grep -c '^## ' "$REVIEW")
  notify "Discogs: $count new records to review" "Open $REVIEW"
else
  notify "Discogs weekly run failed" "See $LOG"
fi
exit $status
