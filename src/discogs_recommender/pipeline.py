"""Orchestrate pipeline stages in order."""

from __future__ import annotations

import logging

from discogs_recommender.audio.rank import run_audio_rank
from discogs_recommender.config import AppConfig
from discogs_recommender.profile.sync import sync_profile
from discogs_recommender.recommend.discover import discover_candidates
from discogs_recommender.recommend.select import select_candidates
from discogs_recommender.ui.preferences import UserPreferences

logger = logging.getLogger(__name__)

STAGES: list[str] = [
    "sync_profile",
    "discover",
    "select",
    "audio_rank",
]

# Old stage names still accepted on the command line.
STAGE_ALIASES = {"score": "select"}


def canonical_stage(name: str) -> str:
    return STAGE_ALIASES.get(name, name)


def list_stages() -> list[str]:
    return list(STAGES)


def run_stage(
    name: str,
    config: AppConfig,
    *,
    force: bool = False,
    user_prefs: UserPreferences | None = None,
) -> None:
    name = canonical_stage(name)
    if name not in STAGES:
        raise KeyError(f"Unknown stage: {name}. Choose from: {', '.join(STAGES)}")
    logger.info("Running stage: %s", name)
    if name == "sync_profile":
        sync_profile(config, force=force)
    elif name == "discover":
        discover_candidates(config, force=force, user_prefs=user_prefs)
    elif name == "select":
        # Preferences only shape discover's pool; select just picks the
        # shortlist from whatever candidates.csv holds.
        select_candidates(config, force=force)
    elif name == "audio_rank":
        profile_path = user_prefs.vibe_profile_path if user_prefs else None
        run_audio_rank(config, force=force, profile_path=profile_path)
    logger.info("Finished stage: %s", name)
