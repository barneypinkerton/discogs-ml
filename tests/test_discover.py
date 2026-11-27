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
OWNED_ARTIST_LABEL = 400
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
        [
            (OWNED_LABEL, None),
            (SUBLABEL, OWNED_LABEL),
            (OTHER_LABEL, None),
            (OWNED_ARTIST_LABEL, None),
        ],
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
    # Owned artist on a label of its own, so it doesn't make another
    # fixture label an affinity label via artist→label expansion.
    _add_release(conn, 18, label=OWNED_ARTIST_LABEL, artist=(100, "Owned"), styles=["Techno"])
    _add_release(conn, 20, label=SUBLABEL, styles=["House"])  # sublabel of owned
    _add_release(conn, 30, styles=["Tech House"], country="Italy", released="1999-05-01")
    _add_release(conn, 31, styles=["House"], country="Italy", released="2010-05-01")
    _add_release(conn, 32, styles=["House"], country="Italy", released="1998-05-01")
    _add_release(conn, 33, styles=["House"], country="Italy", released="1997-05-01")
    conn.commit()
    conn.close()


def _config(tmp_path: Path) -> AppConfig:
    paths = PathsConfig(
        data_root=tmp_path,
        db_path=tmp_path / "db.sqlite",
        embeddings_dir=tmp_path / "embeddings",
        collection_embeddings=tmp_path / "c.npz",
        candidate_embeddings_cache=tmp_path / "cache.npz",
        effnet_model=tmp_path / "m.pb",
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


_ITALY_90S = UserPreferences(preferred_countries=["Italy"], year_from=1995, year_to=2000)
_ITALY_90S_TO_2008 = UserPreferences(
    preferred_countries=["Italy"], year_from=1995, year_to=2008
)


def test_preference_bucket_orders_full_matches_first(config: AppConfig) -> None:
    df = _run(config, _ITALY_90S)
    pref = df[df["bucket"] == "preference"]
    # Italy+90s (2 criteria) first, then Italy only (1).
    assert list(pref["preference_match_count"]) == [2, 2, 2, 1]
    assert set(pref.index[:3]) == {30, 32, 33}
    assert pref.index[3] == 31


def test_partial_matches_get_slots_when_full_matches_could_fill_them(
    config: AppConfig,
) -> None:
    """Three full matches exist but only 3 preference slots: a strict
    match-count order would take all three; the tier split must leave room
    for the partial match.
    """
    config.discover.candidate_pool_limit = 9  # -> 3 preference slots
    config.discover.preference_full_match_share = 0.5
    df = _run(config, _ITALY_90S)
    pref = df[df["bucket"] == "preference"]
    assert list(pref["preference_match_count"]) == [2, 2, 1]
    assert set(pref.index[:2]) <= {30, 32, 33}
    assert pref.index[2] == 31


def test_full_match_share_of_one_restores_strict_order(config: AppConfig) -> None:
    config.discover.candidate_pool_limit = 9
    config.discover.preference_full_match_share = 1.0
    df = _run(config, _ITALY_90S)
    pref = df[df["bucket"] == "preference"]
    assert set(pref.index) == {30, 32, 33}


def _add_year_skewed_releases(config: AppConfig, *, first_id: int, **kwargs) -> None:
    """Ten releases from the newest year plus one from each of ten older
    years — the shape where a newest-first tiebreak returns only the newest.
    """
    conn = sqlite3.connect(config.paths.db_path)
    years = [2008] * 10 + list(range(1995, 2005))
    for offset, year in enumerate(years):
        _add_release(conn, first_id + offset, released=f"{year}-06-01", **kwargs)
    conn.commit()
    conn.close()


def _years(df: pd.DataFrame) -> list[int]:
    return [int(str(r)[:4]) for r in df["released"]]


def test_preference_picks_spread_across_the_year_range(config: AppConfig) -> None:
    _add_year_skewed_releases(config, first_id=500, styles=["House"], country="Italy")
    config.discover.candidate_pool_limit = 30  # -> 10 preference slots
    df = _run(config, _ITALY_90S_TO_2008)
    years = _years(df[df["bucket"] == "preference"])
    assert len(years) == 10
    assert years.count(2008) < 10, "newest year must not take every slot"
    assert len(set(years)) >= 4


def test_discovery_picks_spread_across_years(config: AppConfig) -> None:
    _add_year_skewed_releases(config, first_id=600, styles=["Techno", "Minimal"])
    config.discover.candidate_pool_limit = 20  # -> 10 discovery slots
    df = _run(config)
    years = _years(df[df["bucket"] == "discovery"])
    assert len(years) == 10
    assert years.count(2008) < 10
    assert len(set(years)) >= 4


def test_ordering_is_deterministic(config: AppConfig) -> None:
    _add_year_skewed_releases(config, first_id=500, styles=["House"], country="Italy")
    config.discover.candidate_pool_limit = 30
    first = list(_run(config, _ITALY_90S_TO_2008).index)
    assert list(_run(config, _ITALY_90S_TO_2008).index) == first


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


def test_owned_artists_excluded_in_sql(config: AppConfig) -> None:
    """Release 18 credits an artist you own, so it never takes a pool slot."""
    assert 18 not in _run(config).index


def test_owned_artists_kept_when_exclusion_disabled(config: AppConfig) -> None:
    config.score.exclude_owned_artists = False
    df = _run(config)
    assert 18 in df.index
    # Owned artist's own affinity counts once their releases are allowed.
    assert df.loc[18, "affinity_score"] > 0


def test_affinity_bucket_needs_a_real_artist_or_label_link(config: AppConfig) -> None:
    """With pool room to spare, zero-affinity releases must not be padded in
    as "affinity" rows.
    """
    df = _run(config)
    affinity = df[df["bucket"] == "affinity"]
    assert (affinity["affinity_score"] > 0).all()
    assert 16 not in df.index  # no link, and too many styles for discovery
    assert 31 not in df.index  # no link, no style match, no preferences


def test_release_ids_stay_integers_without_preferences(config: AppConfig) -> None:
    discover_candidates(config, force=True, user_prefs=None)
    assert pd.read_csv(config.paths.candidates_file)["release_id"].dtype == "int64"


def test_discovery_ranks_by_share_of_styles_not_tag_count(config: AppConfig) -> None:
    """Ranking by matched-style COUNT made every discovery pick a 5-style
    (genre-mixed) release. By share, a 2-for-2 release ranks level with a
    5-for-5 one, and a release with styles that aren't yours ranks lower.
    """
    conn = sqlite3.connect(config.paths.db_path)
    many = ["Techno", "Minimal", "Acid", "Electro", "Dub Techno"]
    conn.executemany(  # widen the owned record's styles so 5-for-5 is possible
        "INSERT INTO release_style VALUES (1, ?)", [(s,) for s in many[2:]]
    )
    for rid in range(700, 710):
        _add_release(conn, rid, styles=many)  # 5 of 5 match
    for rid in range(710, 720):
        _add_release(conn, rid, styles=["Techno", "Minimal"])  # 2 of 2 match
    for rid in range(720, 730):
        _add_release(conn, rid, styles=["Techno", "Minimal", "Trance"])  # 2 of 3
    conn.commit()
    conn.close()

    config.discover.candidate_pool_limit = 20  # -> 10 discovery slots
    df = _run(config)
    picks = df[df["bucket"] == "discovery"]
    assert len(picks) == 10
    assert (picks["style_match_share"] == 1.0).all(), "partial matches rank below full ones"
    kinds = {5 if rid < 710 else 2 for rid in picks.index if 700 <= rid < 720}
    assert kinds == {2, 5}, "both 2-style and 5-style releases should be picked"
