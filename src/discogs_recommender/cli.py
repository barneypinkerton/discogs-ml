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
from discogs_recommender.pipeline import STAGES, canonical_stage, list_stages, run_stage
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
    interactive_group = parser.add_mutually_exclusive_group()
    interactive_group.add_argument(
        "--interactive",
        action="store_true",
        help=(
            "Skip the startup prompt and launch the preference wizard directly. "
            "Picks styles, countries, and a year range for discover's preference "
            "bucket (things outside your collection), and/or an audio vibe "
            "profile for audio_rank."
        ),
    )
    interactive_group.add_argument(
        "--no-interactive",
        action="store_true",
        help="Skip the startup prompt and never launch the wizard (collection-derived buckets only).",
    )
    return parser


def _run_wizard(
    config: "AppConfig", *, ask_prefs: bool, ask_vibe: bool  # type: ignore[name-defined]
) -> UserPreferences:
    """Connect to the DB, run the interactive wizard, close the connection."""
    from discogs_recommender.ui.wizard import run_wizard

    conn = sqlite3.connect(config.paths.db_path)
    try:
        return run_wizard(conn, config, ask_prefs=ask_prefs, ask_vibe=ask_vibe)
    finally:
        conn.close()


def _prompt_wants_wizard(*, ask_prefs: bool, ask_vibe: bool) -> bool:
    """Ask at startup whether to launch the wizard, worded for what's actually relevant.

    Skipped (defaults to no) when stdin isn't a TTY, so piped/scripted/cron
    invocations never hang waiting for input.
    """
    if not sys.stdin.isatty():
        return False
    if ask_prefs and ask_vibe:
        prompt = "Set up genre/country/year preferences and/or an audio vibe profile interactively? [y/N]: "
    elif ask_prefs:
        prompt = "Set up genre/country/year preferences interactively? [y/N]: "
    elif ask_vibe:
        prompt = "Set up an audio vibe profile interactively? [y/N]: "
    else:
        return False
    answer = input(prompt).strip().lower()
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

    if args.through:
        args.through = canonical_stage(args.through)
        if args.through not in STAGES:
            parser.error(
                f"argument --through: invalid choice: {args.through!r} "
                f"(choose from {', '.join(STAGES)})"
            )
        idx = STAGES.index(args.through)
        stages_to_run = STAGES[: idx + 1]
    elif args.stage:
        args.stage = canonical_stage(args.stage)
        if args.stage not in STAGES:
            parser.error(
                f"invalid stage: {args.stage!r} (choose from {', '.join(STAGES)})"
            )
        stages_to_run = [args.stage]
    else:
        parser.print_help()
        sys.exit(1)

    config = load_config(args.config)

    # Only ask what's actually relevant to the stage(s) about to run: styles/
    # countries/years only shape discover's preference bucket (score just
    # consumes candidates.csv), the vibe-profile question only affects
    # audio_rank.
    ask_prefs = "discover" in stages_to_run
    ask_vibe = "audio_rank" in stages_to_run

    if args.interactive and not (ask_prefs or ask_vibe):
        logger.info(
            "--interactive has nothing to ask for stage(s) %s; skipping wizard",
            ", ".join(stages_to_run),
        )
        wants_wizard = False
    else:
        wants_wizard = args.interactive or (
            not args.no_interactive
            and _prompt_wants_wizard(ask_prefs=ask_prefs, ask_vibe=ask_vibe)
        )

    user_prefs: UserPreferences | None = (
        _run_wizard(config, ask_prefs=ask_prefs, ask_vibe=ask_vibe) if wants_wizard else None
    )

    prefs_active = user_prefs is not None and not user_prefs.is_empty()

    # Saved picks from config fill in whenever the wizard didn't ask about
    # preferences (unattended/weekly runs, --no-interactive, a "no" at the
    # prompt). An explicit wizard answer, even "none", always wins. Saved
    # picks follow normal caching: they don't force a rebuild like a fresh
    # wizard selection does.
    saved = config.preferences
    if not (wants_wizard and ask_prefs) and ask_prefs and not saved.is_empty():
        user_prefs = UserPreferences(
            preferred_styles=list(saved.styles),
            preferred_countries=list(saved.countries),
            year_from=saved.year_from,
            year_to=saved.year_to,
            vibe_profile_path=user_prefs.vibe_profile_path if user_prefs else None,
        )
        logger.info(
            "Using saved preferences from config: %s style(s), %s country(ies), years %s-%s",
            len(saved.styles), len(saved.countries), saved.year_from, saved.year_to,
        )
    # Preferences change discover's output, and score is built from that
    # output, so force both so a fresh wizard selection always takes effect
    # even when their cached CSVs already exist, without forcing the (slower,
    # API-bound) sync_profile/audio_rank stages too.
    prefs_forced_stages = {"discover", "select"}
    if prefs_active:
        logger.info(
            "Preferences active — forcing discover/select to regenerate even if cached "
            "(use plain --force to also rebuild other stages)"
        )

    def _force_for(name: str) -> bool:
        return args.force or (prefs_active and name in prefs_forced_stages)

    for name in stages_to_run:
        run_stage(name, config, force=_force_for(name), user_prefs=user_prefs)


if __name__ == "__main__":
    main()
