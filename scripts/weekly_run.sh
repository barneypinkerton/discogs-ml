#!/bin/zsh
# The weekly run: refresh the profile, rebuild the pool and picks, audio-rank,
# leave a review list in exports/review/ and email it.
#
# launchd calls this every hour (and at login; see scripts/install_weekly.sh).
# It only does anything when a run is DUE and the Mac is on mains power:
#   due = no review list made since the most recent Friday 18:00.
# So the week's run happens at the first hourly check after Friday 18:00 when
# the Mac is awake and plugged in — Friday evening, or Saturday, or Tuesday.
# Checks that find nothing to do exit at once and write nothing.
# FORCE=1 scripts/weekly_run.sh runs now regardless.
set -uo pipefail

REPO="${0:A:h:h}"
cd "$REPO" || exit 1

# launchd starts jobs with a bare PATH; yt-dlp needs ffmpeg and Deno (Homebrew).
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
PY="$REPO/.venv/bin/python"

DATA_ROOT="$("$PY" -c 'import sys; sys.path.insert(0, "src"); from discogs_recommender.config import load_config; print(load_config().paths.data_root)')" || exit 1
REVIEW_DIR="$DATA_ROOT/exports/review"

# ── Is a run due? ─────────────────────────────────────────────────────────────
# Start of this week = the most recent Friday 18:00 (today's, if it's past 18:00).
week_start=$(date -j -v-fri -v18H -v0M -v0S +%s)
(( week_start > $(date +%s) )) && week_start=$(( week_start - 7 * 86400 ))
newest=0
for f in "$REVIEW_DIR"/review_*.md(N); do
  m=$(stat -f %m "$f"); (( m > newest )) && newest=$m
done
if [[ "${FORCE:-0}" != "1" ]]; then
  (( newest >= week_start )) && exit 0                      # this week's list exists
  pmset -g batt | grep -q "AC Power" || exit 0              # due, but on battery: try next hour
fi

# One run at a time, even if a manual run overlaps the hourly check.
LOCK="$DATA_ROOT/.weekly_run.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  exit 0
fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

TODAY="$(date +%F)"
LOG_DIR="$DATA_ROOT/logs/$TODAY"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/weekly.log"

notify() {  # title, message
  # Backgrounded and never waited on: when the Mac is in a "dark wake" (lid
  # shut or screen off), osascript can hang indefinitely. On 25 Dec that hung
  # the script before the email step until the Mac was restarted.
  /usr/bin/osascript -e "display notification \"$2\" with title \"$1\" sound name \"Glass\"" >/dev/null 2>&1 &
  disown 2>/dev/null || true
}

echo "=== weekly run $(date) ===" >>"$LOG"
LOG_START=$(wc -l <"$LOG")
# --force rebuilds every stage: sync_profile re-reads the wantlist (so keepers
# drop out), discover/select draw a fresh pool. Saved preferences come from
# config/default.yaml since the run is non-interactive.
# caffeinate -i stops the Mac idle-sleeping mid-run. launchd can start the
# job in a brief maintenance wake; without this the run only progressed in
# ~45 s bursts every 15 min and took 5.5 hours on 25 Dec.
/usr/bin/caffeinate -i "$PY" main.py --through audio_rank --force --no-interactive >>"$LOG" 2>&1
run_status=$?  # not "status": that is read-only in zsh and killed the script here on 25 Dec and 1 Jan

# The list this run wrote (named review_<date>.md, or _2, _3 if one exists
# from earlier today), read from this run's own log lines only.
REVIEW="$(tail -n +"$((LOG_START + 1))" "$LOG" | sed -n 's/.*Wrote review list to //p' | tail -1)"

TOP10="$(tail -n +"$((LOG_START + 1))" "$LOG" | sed -n 's/.*Wrote top [0-9]* audio-ranked recommendations to //p' | tail -1)"

# Email the list (or the failure) too: notifications are easy to miss. An
# email problem is logged but never changes the run's exit status.
# Email first, then the (fire-and-forget) notification.
if [[ $run_status -eq 0 && -n "$REVIEW" && -f "$REVIEW" ]]; then
  count=$(grep -c '^## ' "$REVIEW")
  /usr/bin/caffeinate -i "$PY" scripts/email_review.py ${TOP10:+--top10 "$TOP10"} >>"$LOG" 2>&1 \
    || echo "WARNING: emailing the review list failed (see above)" >>"$LOG"
  notify "Discogs: $count new records to review" "Open $REVIEW"
else
  /usr/bin/caffeinate -i "$PY" scripts/email_review.py --failed "$LOG" >>"$LOG" 2>&1 \
    || echo "WARNING: emailing the failure notice failed (see above)" >>"$LOG"
  notify "Discogs weekly run failed" "See $LOG"
fi
echo "=== finished $(date) (exit $run_status) ===" >>"$LOG"
exit $run_status
