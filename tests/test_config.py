"""Tests for config loading: dataclass defaults are the single source of truth."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import yaml

from discogs_recommender.config import (
    AudioConfig,
    DiscoverConfig,
    ProfileConfig,
    SelectConfig,
    _DEFAULT_CONFIG,
    load_config,
)


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DISCOGS_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.delenv("DISCOGS_DB_PATH", raising=False)


def _write(tmp_path: Path, raw: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_empty_yaml_gives_dataclass_defaults(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, {}))
    assert cfg.profile == ProfileConfig()
    assert cfg.discover == DiscoverConfig()
    assert cfg.select == SelectConfig()
    assert cfg.audio == AudioConfig()
    assert cfg.paths.db_path == tmp_path / "data" / "db" / "discogs.sqlite"


def test_default_yaml_has_no_unknown_keys(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="discogs_recommender.config"):
        load_config(_DEFAULT_CONFIG)
    assert not [r for r in caplog.records if "unknown config" in r.getMessage()]


def test_unknown_keys_and_sections_warn(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    raw = {"select": {"max_per_lable": 9}, "label_graph": {}, "paths": {"csv_dir": "csv"}}
    with caplog.at_level(logging.WARNING, logger="discogs_recommender.config"):
        cfg = load_config(_write(tmp_path, raw))
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "select.max_per_lable" in messages
    assert "'label_graph'" in messages
    assert "paths.csv_dir" in messages
    assert cfg.select.max_per_label == SelectConfig().max_per_label


def test_values_are_coerced_to_field_types(tmp_path: Path) -> None:
    raw = {
        "discover": {"vinyl_only": "false", "candidate_pool_limit": "1000"},
        "audio": {"cookies_from_browser": "chrome"},
    }
    cfg = load_config(_write(tmp_path, raw))
    assert cfg.discover.vinyl_only is False  # bool("false") would be True
    assert cfg.discover.candidate_pool_limit == 1000
    assert cfg.audio.cookies_from_browser == "chrome"


def test_invalid_value_names_the_key(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="select.top_n_export"):
        load_config(_write(tmp_path, {"select": {"top_n_export": "lots"}}))


def test_token_cannot_come_from_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("DISCOGS_USER_TOKEN", "from-env")
    with caplog.at_level(logging.WARNING, logger="discogs_recommender.config"):
        cfg = load_config(_write(tmp_path, {"discogs": {"user_token": "from-yaml"}}))
    assert cfg.discogs.user_token == "from-env"
    assert "discogs.user_token" in " ".join(r.getMessage() for r in caplog.records)


def test_preferences_section_loads_lists_and_years(tmp_path: Path) -> None:
    raw = {"preferences": {"styles": ["House", "UK Garage"], "countries": "Spain",
                           "year_from": 1995, "year_to": "2008"}}
    cfg = load_config(_write(tmp_path, raw))
    assert cfg.preferences.styles == ["House", "UK Garage"]
    assert cfg.preferences.countries == ["Spain"]  # a bare string becomes a list
    assert (cfg.preferences.year_from, cfg.preferences.year_to) == (1995, 2008)


def test_no_preferences_section_means_none(tmp_path: Path) -> None:
    assert load_config(_write(tmp_path, {})).preferences.is_empty()


def test_old_names_in_a_config_file_still_load(tmp_path: Path) -> None:
    """Renamed settings: an older config file keeps working."""
    raw = {
        "score": {"top_n_export": 123},
        "paths": {"collection_embeddings": "embeddings/old.npz", "recommendations_file": "exports/old.csv"},
        "audio": {"min_collection_percentile": 40},
    }
    cfg = load_config(_write(tmp_path, raw))
    assert cfg.select.top_n_export == 123
    assert cfg.paths.taste_profile.name == "old.npz"
    assert cfg.paths.shortlist_file.name == "old.csv"
    assert cfg.audio.min_profile_percentile == 40
