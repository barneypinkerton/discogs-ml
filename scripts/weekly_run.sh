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

notify() {  # title, message
  /usr/bin/osascript -e "display notification \"$2\" with title \"$1\" sound name \"Glass\"" >/dev/null 2>&1 || true
}

# One list a week: skip if a review list is less than 6 days old (e.g. a
# manual run earlier in the week). FORCE=1 scripts/weekly_run.sh overrides.
RECENT="$(find "$DATA_ROOT/exports/review" -name 'review_*.md' -mtime -6 2>/dev/null | head -1)"
if [[ -n "$RECENT" && "${FORCE:-0}" != "1" ]]; then
  echo "=== $(date): skipped, a review list from the last 6 days exists ($RECENT) ===" >>"$LOG"
  exit 0
fi

echo "=== weekly run $(date) ===" >>"$LOG"
LOG_START=$(wc -l <"$LOG")
# --force rebuilds every stage: sync_profile re-reads the wantlist (so keepers
# drop out), discover/score draw a fresh pool. Saved preferences come from
# config/default.yaml since the run is non-interactive.
"$PY" main.py --through audio_rank --force --no-interactive >>"$LOG" 2>&1
status=$?

# The list this run wrote (named review_<date>.md, or _2, _3 if one exists
# from earlier today), read from this run's own log lines only.
REVIEW="$(tail -n +"$((LOG_START + 1))" "$LOG" | sed -n 's/.*Wrote review list to //p' | tail -1)"

TOP10="$(tail -n +"$((LOG_START + 1))" "$LOG" | sed -n 's/.*Wrote top [0-9]* audio-ranked recommendations to //p' | tail -1)"

# Email the list (or the failure) too: notifications are easy to miss. An
# email problem is logged but never changes the run's exit status.
if [[ $status -eq 0 && -n "$REVIEW" && -f "$REVIEW" ]]; then
  count=$(grep -c '^## ' "$REVIEW")
  notify "Discogs: $count new records to review" "Open $REVIEW"
  "$PY" scripts/email_review.py ${TOP10:+--top10 "$TOP10"} >>"$LOG" 2>&1 \
    || echo "WARNING: emailing the review list failed (see above)" >>"$LOG"
else
  notify "Discogs weekly run failed" "See $LOG"
  "$PY" scripts/email_review.py --failed "$LOG" >>"$LOG" 2>&1 \
    || echo "WARNING: emailing the failure notice failed (see above)" >>"$LOG"
fi
exit $status
