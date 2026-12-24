"""Email a run's review list, or a failure notice. Called by weekly_run.sh.

    python scripts/email_review.py                       # the latest top10_vN.csv
    python scripts/email_review.py --top10 path/to.csv   # a specific run
    python scripts/email_review.py --failed path/to.log  # the run failed

Needs GMAIL_ADDRESS and GMAIL_APP_PASSWORD in .env (see
discogs_recommender/report/review_email.py). Without them it says so and
exits 0, so an unconfigured email never fails the weekly run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from discogs_recommender.audio.rank import _versioned_top10_files
from discogs_recommender.config import load_config
from discogs_recommender.report.review_email import (
    build_failure_email,
    build_review_email,
    email_settings,
    send,
    write_review_xlsx,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--top10", type=Path, help="final list CSV (default: the newest)")
    parser.add_argument("--failed", type=Path, metavar="LOG", help="send a failure notice with this log")
    args = parser.parse_args()

    config = load_config()  # also loads .env
    settings = email_settings()
    if settings is None:
        print("Email not set up (GMAIL_ADDRESS / GMAIL_APP_PASSWORD missing from .env); skipping")
        return 0

    if args.failed:
        send(build_failure_email(args.failed, settings), settings)
        print(f"Sent failure notice to {settings.recipient}")
        return 0

    top10 = args.top10
    if top10 is None:
        runs = _versioned_top10_files(config.paths.exports_dir / "top10")
        if not runs:
            print("No top10_vN.csv found; nothing to email")
            return 1
        top10 = runs[-1][1]
    top = pd.read_csv(top10)
    xlsx = write_review_xlsx(top, config.paths.exports_dir / "review" / f"{top10.stem}_review.xlsx")
    send(build_review_email(top, settings, attachment=xlsx), settings)
    print(f"Emailed {len(top)} records from {top10.name} to {settings.recipient} (attached {xlsx.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
