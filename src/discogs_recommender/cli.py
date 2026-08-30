"""Command-line interface for the recommendation pipeline."""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from pathlib import Path

# Allow running without pip install -e .
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from discogs_recommender.config import load_config
from discogs_recommender.pipeline import STAGES, list_stages, run_stage
from discogs_recommender.ui.preferences import UserPreferences

logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Discogs recommendation pipeline",
    )
    parser.add_argument(
        "stage",
        nargs="?",
        help=f"Stage to run. Available: {', '.join(STAGES)}",
    )
    parser.add_argument(
        "--through",
        metavar="STAGE",
        help="Run all stages up to and including STAGE",
    )
    parser.add_argument(
        "--list-stages",
        action="store_true",
        help="Print pipeline stages and exit",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild outputs even if cache files exist",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML config (default: config/default.yaml)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help=(
            "Skip the startup prompt and launch the preference wizard directly. "
            "Prompts for styles, countries, and a year range to boost in scoring."
        ),
    )
    parser.add_argument(
        "--no-interactive",
        action="store_true",
        help="Skip the startup prompt and never launch the wizard (use config-file preferences only).",
    )
    return parser


def _run_wizard(config: "AppConfig") -> UserPreferences:  # type: ignore[name-defined]
    """Connect to the DB, run the interactive wizard, close the connection."""
    from discogs_recommender.ui.wizard import run_wizard

    conn = sqlite3.connect(config.paths.db_path)
    try:
        return run_wizard(conn, config)
    finally:
        conn.close()


def _prompt_wants_wizard() -> bool:
    """Ask at startup whether to launch the preference wizard.

    Skipped (defaults to no) when stdin isn't a TTY, so piped/scripted/cron
    invocations never hang waiting for input.
    """
    if not sys.stdin.isatty():
        return False
    answer = input(
        "Set up genre/country/year preferences interactively? [y/N]: "
    ).strip().lower()
    return answer in ("y", "yes")


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.list_stages:
        for i, name in enumerate(list_stages(), start=1):
            print(f"{i}. {name}")
        return

    config = load_config(args.config)

    wants_wizard = args.interactive or (
        not args.no_interactive
        and (args.through or args.stage)
        and _prompt_wants_wizard()
    )

    user_prefs: UserPreferences | None = None
    if wants_wizard:
        user_prefs = _run_wizard(config)
    elif not config.preferences.is_empty():
        user_prefs = UserPreferences.from_config(config)
        logger.info(
            "Using preferences from config: %s style(s), %s country(ies), boost +%s",
            len(user_prefs.preferred_styles),
            len(user_prefs.preferred_countries),
            user_prefs.boost_strength,
        )

    prefs_active = user_prefs is not None and not user_prefs.is_empty()
    # discover/score are the only stages preferences affect; force just those
    # so a fresh wizard/config selection always takes effect even when their
    # cached CSVs already exist, without forcing the (slower, API-bound)
    # build_labels/sync_profile/audio_rank stages too.
    prefs_forced_stages = {"discover", "score"}
    if prefs_active:
        logger.info(
            "Preferences active — forcing discover/score to regenerate even if cached "
            "(use plain --force to also rebuild other stages)"
        )

    def _force_for(name: str) -> bool:
        return args.force or (prefs_active and name in prefs_forced_stages)

    if args.through:
        idx = STAGES.index(args.through)
        for name in STAGES[: idx + 1]:
            run_stage(name, config, force=_force_for(name), user_prefs=user_prefs)
    elif args.stage:
        run_stage(args.stage, config, force=_force_for(args.stage), user_prefs=user_prefs)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
