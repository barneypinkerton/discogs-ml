"""Write the flat CSVs the Tableau dashboards read (see docs/tableau.md).

Usage:
    python scripts/export_for_tableau.py [--out DIR]

Defaults to $DISCOGS_DATA_ROOT/tableau/, outside the repo. Re-run after a
weekly run, then refresh the data sources in Tableau.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from discogs_recommender.config import load_config
from discogs_recommender.report.tableau import export


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=cfg.paths.data_root / "tableau")
    args = parser.parse_args()
    for name, n in export(cfg, args.out).items():
        print(f"{n:>6,} rows  {args.out / name}")


if __name__ == "__main__":
    main()
