"""End-to-end tests for discover_candidates against a tiny SQLite catalog.

The fixture DB mirrors the discogs-xml2db tables discover reads. Each release
is built to exercise exactly one rule, so a failure names the rule that broke.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from discogs_recommender.config import (
    AppConfig,
    AudioConfig,
    DiscogsApiConfig,
    DiscoverConfig,
    PathsConfig,
    ProfileConfig,
    ScoreConfig,
)
from discogs_recommender.recommend.discover import (
    _preference_criteria,
    discover_candidates,
)
from discogs_recommender.ui.preferences import UserPreferences

_SCHEMA = """
CREATE TABLE release (id INTEGER PRIMARY KEY, title TEXT, country TEXT,
                      released TEXT, master_id INTEGER);
CREATE TABLE release_genre (release_id INTEGER, genre TEXT);
CREATE TABLE release_style (release_id INTEGER, style TEXT);
CREATE TABLE release_artist (release_id INTEGER, artist_id INTEGER,
                             artist_name TEXT, extra INTEGER);
CREATE TABLE release_label (release_id INTEGER, label_id INTEGER, label_name TEXT);
CREATE TABLE release_format (release_id INTEGER, name TEXT, descriptions TEXT);
CREATE TABLE label (id INTEGER PRIMARY KEY, parent_id INTEGER);
"""

OWNED_LABEL = 200
SUBLABEL = 201  # child of OWNED_LABEL — reached only via family expansion
OTHER_LABEL = 300
OWNED_MASTER = 50


def _add_release(
    conn: sqlite3.Connection,
    rid: int,
    *,
    styles: list[str],
    label: int = OTHER_LABEL,
    artist: tuple[int, str] | None = None,
    genre: str = "Electronic",
    country: str = "UK",
    released: str = "2015-01-01",
    master_id: int | None = None,
    fmt: tuple[str, str] = ("Vinyl", '12", 33 ⅓ RPM'),
) -> None:
    artist_id, artist_name = artist or (1000 + rid, f"Artist {rid}")
    conn.execute(
        "INSERT INTO release VALUES (?, ?, ?, ?, ?)",
        (rid, f"Title {rid}", country, released, master_id),
    )
    conn.execute("INSERT INTO release_genre VALUES (?, ?)", (rid, genre))
    conn.executemany(
        "INSERT INTO release_style VALUES (?, ?)", [(rid, s) for s in styles]
    )
    conn.execute(
        "INSERT INTO release_artist VALUES (?, ?, ?, 0)", (rid, artist_id, artist_name)
    )
    conn.execute(
        "INSERT INTO release_label VALUES (?, ?, ?)", (rid, label, f"Label {label}")
    )
    conn.execute("INSERT INTO release_format VALUES (?, ?, ?)", (rid, *fmt))


def _build_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(_SCHEMA)
    conn.executemany(
        "INSERT INTO label VALUES (?, ?)",
        [(OWNED_LABEL, None), (SUBLABEL, OWNED_LABEL), (OTHER_LABEL, None)],
    )
    owned = dict(label=OWNED_LABEL, styles=["Techno", "Minimal"])

    # The one owned record. Its styles become the discovery match list.
    _add_release(conn, 1, master_id=OWNED_MASTER, artist=(100, "Owned"), **owned)

    _add_release(conn, 10, label=OWNED_LABEL, styles=["Techno"])  # affinity only
    _add_release(conn, 11, styles=["Techno", "Minimal"])  # discovery only
    _add_release(conn, 12, **owned)  # affinity AND discovery
    _add_release(conn, 13, master_id=OWNED_MASTER, **owned)  # other pressing
    _add_release(conn, 14, artist=(194, "Various"), **owned)  # compilation
    _add_release(conn, 15, fmt=("CD", "Album"), **owned)  # not vinyl
    _add_release(conn, 16, styles=["Techno", "Minimal", "A", "B", "C", "D"])  # tag spam
    _add_release(conn, 17, genre="Rock", **owned)  # wrong genre
    _add_release(conn, 20, label=SUBLABEL, styles=["House"])  # sublabel of owned
    _add_release(conn, 30, styles=["Tech House"], country="Italy", released="1999-05-01")
    _add_release(conn, 31, styles=["House"], country="Italy", released="2010-05-01")
    conn.commit()
    conn.close()


def _config(tmp_path: Path) -> AppConfig:
    paths = PathsConfig(
        data_root=tmp_path,
        csv_dir=tmp_path / "csv",
        db_path=tmp_path / "db.sqlite",
        labels_xml=tmp_path / "labels.xml",
        catalog_dir=tmp_path / "catalog",
        label_data_file=tmp_path / "label_data.json",
        label_family_file=tmp_path / "label_family.json",
        embeddings_dir=tmp_path / "embeddings",
        collection_embeddings=tmp_path / "c.npz",
        candidate_embeddings_cache=tmp_path / "cache.npz",
        effnet_model=tmp_path / "m.pb",
        top10_file=tmp_path / "exports" / "top10.csv",
        exports_dir=tmp_path / "exports",
        profile_dir=tmp_path / "profile",
        profile_releases=tmp_path / "profile" / "releases.json",
        candidates_file=tmp_path / "exports" / "candidates.csv",
        recommendations_file=tmp_path / "exports" / "recs.csv",
        candidate_audio_dir=tmp_path / "audio",
    )
    return AppConfig(
        paths=paths,
        discogs=DiscogsApiConfig(user_token="x", username="y"),
        profile=ProfileConfig(),
        discover=DiscoverConfig(candidate_pool_limit=1000),
        score=ScoreConfig(),
        audio=AudioConfig(),
    )


@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    cfg = _config(tmp_path)
    _build_db(cfg.paths.db_path)
    cfg.paths.profile_releases.parent.mkdir(parents=True)
    cfg.paths.profile_releases.write_text(
        json.dumps(
            {
                "truncated": False,
                "releases": [
                    {
                        "release_id": 1,
                        "artist_ids": [100],
                        "label_ids": [OWNED_LABEL],
                        "source": "collection",
                    }
                ],
            }
        )
    )
    return cfg


def _run(config: AppConfig, prefs: UserPreferences | None = None) -> pd.DataFrame:
    discover_candidates(config, force=True, user_prefs=prefs)
    df = pd.read_csv(config.paths.candidates_file)
    return df.set_index("release_id")


def test_excludes_owned_compilations_non_vinyl_and_other_genres(config: AppConfig) -> None:
    df = _run(config)
    for rid, reason in [
        (1, "owned"),
        (13, "another pressing of an owned master"),
        (14, "Various Artists compilation"),
        (15, "not vinyl"),
        (17, "not Electronic"),
    ]:
        assert rid not in df.index, f"release {rid} should be excluded ({reason})"


def test_bucket_attribution_prefers_the_narrowest_bucket(config: AppConfig) -> None:
    df = _run(config)
    assert df.loc[10, "bucket"] == "affinity"
    assert df.loc[11, "bucket"] == "discovery"
    # Qualifies for both; discovery is narrower than affinity, so it wins.
    assert df.loc[12, "bucket"] == "discovery"


def test_discovery_requires_min_matches_and_caps_total_styles(config: AppConfig) -> None:
    df = _run(config)
    discovery = set(df.index[df["bucket"] == "discovery"])
    assert 10 not in discovery  # one matched style, below min_style_match_count=2
    assert 16 not in discovery  # six styles total, above max_release_styles=5
    assert df.loc[11, "style_match_count"] == 2


def test_label_family_expansion_reaches_sublabels(config: AppConfig) -> None:
    dc = config.discover
    df = _run(config)
    # affinity_score = best label score + best artist score. Both releases'
    # artists are new, but they sit on top labels, so cross-expansion gives
    # each the same label_to_artist_decay artist score.
    label_weight = config.profile.collection_weight
    assert df.loc[10, "affinity_score"] == pytest.approx(
        label_weight + dc.label_to_artist_decay
    )
    assert df.loc[20, "affinity_score"] == pytest.approx(
        label_weight * dc.family_decay + dc.label_to_artist_decay
    )


def test_preference_bucket_ranks_by_criteria_matched(config: AppConfig) -> None:
    prefs = UserPreferences(preferred_countries=["Italy"], year_from=1995, year_to=2000)
    df = _run(config, prefs)
    pref = df[df["bucket"] == "preference"]
    assert list(pref.index) == [30, 31]  # Italy+1999 (2) outranks Italy+2010 (1)
    assert list(pref["preference_match_count"]) == [2, 1]


def test_no_preference_bucket_without_wizard_input(config: AppConfig) -> None:
    df = _run(config, UserPreferences())
    assert "preference" not in set(df["bucket"])


def test_preference_criteria_binds_params_in_condition_order() -> None:
    prefs = UserPreferences(
        preferred_styles=["Dub Techno"],
        preferred_countries=["Italy", "Germany"],
        year_from=1995,
        year_to=2000,
    )
    conditions, params = _preference_criteria(prefs)
    assert len(conditions) == 3
    assert params == ["Dub Techno", "Italy", "Germany", 1995, 2000]
    assert sum(c.count("?") for c in conditions) == len(params)
