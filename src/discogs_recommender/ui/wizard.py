"""Interactive pre-run wizard for explicit recommendation preferences."""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

import questionary

from discogs_recommender.ui.preferences import UserPreferences

_TOP_STYLES_SQL = """
    SELECT rs.style, COUNT(*) AS n
    FROM release_style rs
    JOIN release_genre rg ON rs.release_id = rg.release_id
    WHERE rg.genre = 'Electronic'
    GROUP BY rs.style
    ORDER BY n DESC
    LIMIT 40
"""

_TOP_COUNTRIES_SQL = """
    SELECT r.country, COUNT(*) AS n
    FROM release r
    JOIN release_genre rg ON r.id = rg.release_id
    WHERE rg.genre = 'Electronic'
      AND r.country IS NOT NULL AND r.country != ''
    GROUP BY r.country
    ORDER BY n DESC
    LIMIT 25
"""



def parse_year_range(text: str) -> tuple[int, int] | None:
    """Parse "1993-2005" or a single year "1999" (= 1999-1999).

    A reversed range is swapped. Returns None for blank or unparseable input.
    """
    text = text.strip()
    if not text:
        return None
    parts = [p.strip() for p in text.split("-", 1)] if "-" in text else [text, text]
    try:
        start, end = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    return (start, end) if start <= end else (end, start)


def run_wizard(
    conn: sqlite3.Connection,
    config=None,
    *,
    ask_prefs: bool = True,
    ask_vibe: bool = True,
) -> UserPreferences:
    """Prompt for explicit preferences relevant to the stage(s) about to run.

    *ask_prefs* gates the style/country/year questions — these only shape
    `discover`'s preference bucket. *ask_vibe* gates the vibe-profile
    question — only relevant to `audio_rank`. If *config* is None, the
    vibe-profile question is skipped regardless.

    Choices are derived from the actual DB so only real options are shown.
    """
    selected_styles: list[str] = []
    selected_countries: list[str] = []
    year_from: int | None = None
    year_to: int | None = None

    if ask_prefs:
        print("\n=== Recommendation Preferences ===")
        print("Your collection/wantlist always drives the affinity and discovery picks.")
        print("Anything you choose here gets its own share of the results (about a third),")
        print("for styles, countries, or eras your collection doesn't already point at.")
        print("Releases matching all of your picks come first.\n")

        styles = [row[0] for row in conn.execute(_TOP_STYLES_SQL).fetchall()]
        selected_styles = questionary.checkbox(
            "Styles to explore? (space to select, enter to skip all)",
            choices=styles,
        ).ask() or []

        countries = [row[0] for row in conn.execute(_TOP_COUNTRIES_SQL).fetchall()]
        selected_countries = questionary.checkbox(
            "Preferred release countries? (space to select, enter to skip all)",
            choices=countries,
        ).ask() or []

        year_input: str = (
            questionary.text(
                "Preferred years? (e.g. 1993-2005 or 1999, leave blank to skip)",
                default="",
            ).ask()
            or ""
        ).strip()
        years = parse_year_range(year_input)
        if years:
            year_from, year_to = years
        elif year_input:
            print("  Could not parse year range — skipping.")

    vibe_profile_path: Path | None = None
    if ask_vibe and config is not None:
        vibe_profile_path = _ask_vibe_profile(config)

    prefs = UserPreferences(
        preferred_styles=selected_styles,
        preferred_countries=selected_countries,
        year_from=year_from,
        year_to=year_to,
        vibe_profile_path=vibe_profile_path,
    )

    if ask_prefs:
        if prefs.is_empty():
            print("\nNo preferences set — collection-derived picks only.\n")
        else:
            parts = []
            if selected_styles:
                parts.append(f"{len(selected_styles)} style(s): {', '.join(selected_styles[:3])}{'…' if len(selected_styles) > 3 else ''}")
            if selected_countries:
                parts.append(f"{len(selected_countries)} country(ies): {', '.join(selected_countries[:3])}{'…' if len(selected_countries) > 3 else ''}")
            if year_from and year_to:
                parts.append(f"years {year_from}–{year_to}")
            print(f"\nPreferences: {' | '.join(parts)}\n")

    if vibe_profile_path:
        print(f"Audio vibe profile: {vibe_profile_path.name}\n")

    return prefs


def _ask_vibe_profile(config) -> Path | None:
    """Optionally build a custom vibe-profile NPZ from a folder of songs."""
    print("\n=== Audio Vibe Profile ===")
    wants_vibe = questionary.confirm(
        "Build a custom audio vibe from specific songs? (uses EffNet — takes a minute)",
        default=False,
    ).ask()

    if not wants_vibe:
        return None

    music_dir_str = questionary.path(
        "Folder containing your favourite songs (MP3/WAV/FLAC):",
    ).ask()
    if not music_dir_str:
        print("  No folder given — skipping vibe profile.")
        return None

    music_dir = Path(music_dir_str.strip().replace("\\ ", " ")).expanduser().resolve()
    if not music_dir.is_dir():
        print(f"  Folder not found: {music_dir} — skipping.")
        return None

    default_name = f"vibe_{date.today().isoformat()}.npz"
    profile_name = (
        questionary.text(
            "Name for this vibe profile (saved to your embeddings folder):",
            default=default_name,
        ).ask()
        or default_name
    ).strip()
    if not profile_name.endswith(".npz"):
        profile_name += ".npz"

    save_path = config.paths.embeddings_dir / profile_name

    print(f"\nBuilding vibe profile from {music_dir} …")
    try:
        from discogs_recommender.audio.embed import build_vibe_profile
        return build_vibe_profile(
            music_dir,
            config.paths.effnet_model,
            save_path,
        )
    except Exception as exc:
        print(f"  ERROR building vibe profile: {exc}")
        return None
