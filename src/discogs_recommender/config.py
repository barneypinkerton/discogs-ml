"""Load configuration from YAML and environment variables.

The dataclasses below are the single source of truth for defaults. YAML values
override them key by key; a missing key falls back to the dataclass default,
and an unrecognised key logs a warning instead of being silently ignored.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

import yaml
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG = _REPO_ROOT / "config" / "default.yaml"


def _expand(path: str | Path, data_root: Path) -> Path:
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return data_root / p


@dataclass
class PathsConfig:
    data_root: Path
    db_path: Path
    embeddings_dir: Path
    taste_profile: Path
    candidate_embeddings_cache: Path
    effnet_model: Path
    exports_dir: Path
    profile_dir: Path
    profile_releases: Path
    candidates_file: Path
    shortlist_file: Path
    candidate_audio_dir: Path
    # Excerpt (screening) embeddings, kept apart from full-track ones in
    # candidate_embeddings_cache so the two are never mixed. Optional so
    # hand-built configs (tests) needn't set it; see screen_cache_path().
    candidate_screen_cache: Path | None = None

    def screen_cache_path(self) -> Path:
        return self.candidate_screen_cache or self.candidate_embeddings_cache.with_name(
            "candidate_screen_cache.npz"
        )


# PathsConfig field -> (YAML key, default relative to data root, env override).
# db_path is spelled db_file in YAML for backwards compatibility.
_PATH_DEFAULTS: dict[str, tuple[str, str, str | None]] = {
    "db_path": ("db_file", "db/discogs.sqlite", "DISCOGS_DB_PATH"),
    "embeddings_dir": ("embeddings_dir", "embeddings", None),
    "taste_profile": (
        "taste_profile", "embeddings/tech_embedz.npz", None
    ),
    "candidate_embeddings_cache": (
        "candidate_embeddings_cache", "embeddings/candidate_embeddings_cache.npz", None
    ),
    "effnet_model": (
        "effnet_model", "embeddings/discogs_artist_embeddings-effnet-bs64-1.pb", None
    ),
    "exports_dir": ("exports_dir", "exports", None),
    "profile_dir": ("profile_dir", "profile", None),
    "profile_releases": ("profile_releases", "profile/releases.json", None),
    "candidates_file": ("candidates_file", "exports/candidates.csv", None),
    "shortlist_file": (
        "shortlist_file", "exports/shortlist.csv", None
    ),
    "candidate_audio_dir": ("candidate_audio_dir", "candidate_audio", None),
    "candidate_screen_cache": (
        "candidate_screen_cache", "embeddings/candidate_screen_cache.npz", None
    ),
}


@dataclass
class DiscogsApiConfig:
    user_token: str
    username: str
    requests_per_min: int = 55
    per_page: int = 50
    timeout_s: int = 40
    max_retries: int = 7


@dataclass
class ProfileConfig:
    collection_weight: float = 1.0
    wantlist_weight: float = 1.5


@dataclass
class DiscoverConfig:
    family_decay: float = 0.85
    sibling_decay_factor: float = 0.7
    artist_to_label_decay: float = 0.7
    label_to_artist_decay: float = 0.5
    top_artists_for_expansion: int = 10_000
    top_labels_for_expansion: int = 1_500
    candidate_pool_limit: int = 50_000
    discovery_pool_fraction: float = 0.5
    preference_full_match_share: float = 1.0
    min_style_match_count: int = 2
    max_release_styles: int = 5
    vinyl_only: bool = True
    genre: str = "Electronic"
    sql_batch_size: int = 500


@dataclass
class AudioConfig:
    top_n_final: int = 20
    cache_audio: bool = True
    download_timeout_s: int = 120
    max_videos_per_release: int = 3
    download_workers: int = 8
    history_exclusion_runs: int = 0
    n_clusters: int = 4
    min_profile_percentile: float = 25.0
    screen_slice_positions: list[float] = field(default_factory=lambda: [0.2, 0.5, 0.8])
    screen_slice_s: float = 20.0
    confirm_top_n: int = 40
    keep_audio: bool = False
    cookies_from_browser: str = ""
    auto_update_ytdlp: bool = True
    # have/want caps apply during the final pick, so only the handful of
    # releases actually considered for the top N get looked up.
    max_have_count: int = 600
    max_want_count: int = 0  # 0 = no cap; see want_have_weight
    # Final ranking = audio percentile + this many points per doubling of
    # want over have (log2 ratio, clipped to +-3). 0 = rank on audio alone.
    want_have_weight: float = 10.0


@dataclass
class SelectConfig:
    max_per_artist: int = 2
    max_per_label: int = 3
    top_n_export: int = 500
    exclude_owned_artists: bool = True
    exclude_previously_shown: bool = True
    skip_audio_scored: bool = True


@dataclass
class PreferencesConfig:
    """Saved wizard picks, used for the preference bucket whenever the wizard
    doesn't ask (unattended/weekly runs, --no-interactive, or answering no at
    the startup prompt). Answering the wizard always takes priority.
    """

    styles: list[str] = field(default_factory=list)
    countries: list[str] = field(default_factory=list)
    year_from: int | None = None
    year_to: int | None = None

    def is_empty(self) -> bool:
        return not (self.styles or self.countries or self.year_from or self.year_to)


@dataclass
class AppConfig:
    paths: PathsConfig
    discogs: DiscogsApiConfig
    profile: ProfileConfig
    discover: DiscoverConfig
    select: SelectConfig
    audio: AudioConfig
    preferences: PreferencesConfig = field(default_factory=PreferencesConfig)
    repo_root: Path = field(default_factory=lambda: _REPO_ROOT)
    vendor_discogs_xml2db: Path = field(
        default_factory=lambda: _REPO_ROOT / "vendor" / "discogs-xml2db"
    )


_KNOWN_SECTIONS = {"paths", "discogs", "profile", "discover", "select", "audio", "preferences"}

# Names that were renamed: old YAML names are still read (with a log note), so
# an older config file keeps working. _RENAMED_SECTIONS maps whole sections;
# _RENAMED_KEYS maps keys within a section.
_RENAMED_SECTIONS = {"score": "select"}
_RENAMED_KEYS = {
    "paths": {"collection_embeddings": "taste_profile", "recommendations_file": "shortlist_file"},
    "audio": {"min_collection_percentile": "min_profile_percentile"},
}


def _apply_renames(section: str, raw: dict[str, Any] | None) -> dict[str, Any]:
    raw = dict(raw or {})
    for old, new in _RENAMED_KEYS.get(section, {}).items():
        if old in raw:
            logger.info("Config %s.%s is now %s.%s (old name still read)", section, old, section, new)
            raw.setdefault(new, raw.pop(old))
    return raw


def _to_bool(value: Any) -> bool:
    # bool("false") is True, so strings need parsing rather than a cast.
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "on", "1"):
            return True
        if lowered in ("false", "no", "off", "0", ""):
            return False
        raise ValueError(f"not a boolean: {value!r}")
    return bool(value)


# Field annotations are strings under `from __future__ import annotations`.
def _to_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def _to_optional_int(value: Any) -> int | None:
    return None if value in (None, "") else int(value)


_COERCE = {
    "int": int,
    "float": float,
    "str": str,
    "bool": _to_bool,
    "list[str]": _to_str_list,
    "list[float]": lambda v: [float(x) for x in (v if isinstance(v, (list, tuple)) else [v])],
    "int | None": _to_optional_int,
}

_T = TypeVar("_T")


def _warn_unknown(section: str, keys: set[str]) -> None:
    for key in sorted(keys):
        logger.warning("Ignoring unknown config key %s.%s", section, key)


def _section(cls: type[_T], raw: dict[str, Any] | None, name: str, **fixed: Any) -> _T:
    """Build *cls* from a YAML section, falling back to the dataclass defaults.

    *fixed* supplies values that never come from YAML (e.g. secrets from the
    environment); those keys are treated as unknown if they appear in YAML.
    """
    raw = _apply_renames(name, raw)
    settable = {f.name: f for f in fields(cls) if f.name not in fixed}
    _warn_unknown(name, set(raw) - set(settable))
    kwargs: dict[str, Any] = dict(fixed)
    for key, value in raw.items():
        f = settable.get(key)
        if f is None:
            continue
        try:
            kwargs[key] = _COERCE[str(f.type)](value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid config value {name}.{key}={value!r}: {exc}") from exc
    return cls(**kwargs)


def _paths(raw: dict[str, Any] | None, data_root: Path) -> PathsConfig:
    raw = _apply_renames("paths", raw)
    yaml_keys = {yaml_key for yaml_key, _, _ in _PATH_DEFAULTS.values()}
    _warn_unknown("paths", set(raw) - yaml_keys)
    resolved: dict[str, Path] = {}
    for attr, (yaml_key, default, env_var) in _PATH_DEFAULTS.items():
        value = (env_var and os.environ.get(env_var)) or raw.get(yaml_key, default)
        resolved[attr] = _expand(value, data_root)
    return PathsConfig(data_root=data_root, **resolved)


def load_config(config_path: Path | None = None) -> AppConfig:
    load_dotenv(_REPO_ROOT / ".env")
    config_path = config_path or _DEFAULT_CONFIG
    with open(config_path, encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    for old, new in _RENAMED_SECTIONS.items():
        if old in raw:
            logger.info("Config section %r is now %r (old name still read)", old, new)
            raw[new] = {**raw.pop(old), **(raw.get(new) or {})}
    for section in sorted(set(raw) - _KNOWN_SECTIONS):
        logger.warning("Ignoring unknown config section %r", section)

    data_root = Path(
        os.environ.get("DISCOGS_DATA_ROOT", str(Path.home() / "DiscogsData"))
    ).expanduser()

    return AppConfig(
        paths=_paths(raw.get("paths"), data_root),
        discogs=_section(
            DiscogsApiConfig,
            raw.get("discogs"),
            "discogs",
            user_token=os.environ.get("DISCOGS_USER_TOKEN", "").strip(),
            username=os.environ.get("DISCOGS_USERNAME", "").strip(),
        ),
        profile=_section(ProfileConfig, raw.get("profile"), "profile"),
        discover=_section(DiscoverConfig, raw.get("discover"), "discover"),
        select=_section(SelectConfig, raw.get("select"), "select"),
        audio=_section(AudioConfig, raw.get("audio"), "audio"),
        preferences=_section(PreferencesConfig, raw.get("preferences"), "preferences"),
    )
