"""Shared URL builders used by both the score and audio_rank stages."""

from __future__ import annotations


def discogs_release_url(release_id: int) -> str:
    return f"https://www.discogs.com/release/{int(release_id)}"
