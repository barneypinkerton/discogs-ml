"""Tests for recommendation selection helpers."""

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
from discogs_recommender.profile.owned import _parse_artist_ids
from discogs_recommender.recommend.score import select_recommendations


def _minimal_config() -> AppConfig:
    root = PathsConfig(
        data_root=Path("/tmp"),
        db_path=Path("/tmp/db.sqlite"),
        embeddings_dir=Path("/tmp/embeddings"),
        collection_embeddings=Path("/tmp/c.npz"),
        candidate_embeddings_cache=Path("/tmp/candidate_cache.npz"),
        effnet_model=Path("/tmp/m.pb"),
        exports_dir=Path("/tmp/exports"),
        profile_dir=Path("/tmp/profile"),
        profile_releases=Path("/tmp/profile/releases.json"),
        candidates_file=Path("/tmp/exports/candidates.csv"),
        recommendations_file=Path("/tmp/exports/recs.csv"),
        candidate_audio_dir=Path("/tmp/audio"),
    )
    return AppConfig(
        paths=root,
        discogs=DiscogsApiConfig(user_token="x", username="y"),
        profile=ProfileConfig(),
        discover=DiscoverConfig(),
        score=ScoreConfig(max_per_artist=1, max_per_label=1),
        audio=AudioConfig(),
    )


def test_artist_cap():
    config = _minimal_config()
    config.score.max_per_artist = 2
    config.score.max_per_label = 10
    df = pd.DataFrame(
        {
            "artist_ids": ["[1]", "[1]", "[1]", "[2]"],
            "artists": [["A"], ["A"], ["A"], ["B"]],
            "title": ["One", "Two", "Three", "Four"],
            "master_id": [101, 102, 103, 104],
            "labels": [["L1"], ["L2"], ["L3"], ["L4"]],
            "affinity_score": [4.0, 3.0, 2.0, 1.0],
        }
    )
    out = select_recommendations(df, config)
    assert len(out) == 3
    assert (
        sum(_parse_artist_ids(r["artist_ids"])[0] == 1 for _, r in out.iterrows()) == 2
    )


def test_dedupes_same_master():
    config = _minimal_config()
    config.score.top_n_export = 10
    config.score.max_per_artist = 5
    config.score.max_per_label = 5
    df = pd.DataFrame(
        {
            "release_id": [1, 2, 3],
            "master_id": [999, 999, 1000],
            "artist_ids": ["[1]", "[1]", "[2]"],
            "artists": [["A"], ["A"], ["B"]],
            "labels": [["L1"], ["L1"], ["L2"]],
            "affinity_score": [3.0, 2.0, 1.0],
        }
    )
    out = select_recommendations(df, config)
    assert list(out["release_id"]) == [1, 3]


def test_label_cap():
    config = _minimal_config()
    config.score.top_n_export = 10
    config.score.max_per_artist = 10
    config.score.max_per_label = 2
    df = pd.DataFrame(
        {
            "release_id": [1, 2, 3, 4],
            "master_id": [10, 11, 12, 13],
            "label_ids": ["[100]", "[100]", "[100]", "[200]"],
            "artists": [["A"], ["B"], ["C"], ["D"]],
            "labels": [["Same"], ["Same"], ["Same"], ["Other"]],
            "affinity_score": [4.0, 3.0, 2.0, 1.0],
        }
    )
    out = select_recommendations(df, config)
    assert len(out) == 3
    assert sum(1 for _, r in out.iterrows() if r["labels"] == ["Same"]) == 2


def _bucketed_frame(n_affinity: int, n_discovery: int) -> pd.DataFrame:
    """Distinct artist/label/master per row so only bucket quotas bind."""
    rows = []
    for i in range(n_affinity + n_discovery):
        bucket = "affinity" if i < n_affinity else "discovery"
        rows.append(
            {
                "release_id": i,
                "master_id": 1000 + i,
                "artist_ids": f"[{i}]",
                "artists": [f"A{i}"],
                "label_ids": f"[{5000 + i}]",
                "labels": [f"L{i}"],
                "title": f"T{i}",
                "bucket": bucket,
                "affinity_score": float(n_affinity - i) if bucket == "affinity" else 0.0,
                "style_match_count": 0 if bucket == "affinity" else 3,
            }
        )
    return pd.DataFrame(rows)


def test_bucket_quota_split():
    """Both pools deep enough: each gets exactly its proportional share."""
    config = _minimal_config()
    config.score.top_n_export = 10
    config.score.max_per_artist = 10
    config.score.max_per_label = 10
    config.discover.discovery_pool_fraction = 0.5

    out = select_recommendations(_bucketed_frame(20, 20), config)
    counts = out["bucket"].value_counts().to_dict()
    assert len(out) == 10
    assert counts == {"affinity": 5, "discovery": 5}


def test_bucket_backfill_when_affinity_short():
    """Affinity pool can't fill its quota, so discovery backfills the gap."""
    config = _minimal_config()
    config.score.top_n_export = 10
    config.score.max_per_artist = 10
    config.score.max_per_label = 10
    config.discover.discovery_pool_fraction = 0.5

    # only 2 affinity rows available against a target of 5
    out = select_recommendations(_bucketed_frame(2, 20), config)
    counts = out["bucket"].value_counts().to_dict()
    assert len(out) == 10, "backfill should still reach top_n_export"
    assert counts["affinity"] == 2
    assert counts["discovery"] == 8


def test_bucket_backfill_when_discovery_short():
    """Mirror case: discovery is thin, affinity backfills."""
    config = _minimal_config()
    config.score.top_n_export = 10
    config.score.max_per_artist = 10
    config.score.max_per_label = 10
    config.discover.discovery_pool_fraction = 0.5

    out = select_recommendations(_bucketed_frame(20, 3), config)
    counts = out["bucket"].value_counts().to_dict()
    assert len(out) == 10
    assert counts["discovery"] == 3
    assert counts["affinity"] == 7


def _three_bucket_frame(n_each: int) -> pd.DataFrame:
    rows = []
    i = 0
    for bucket in ("preference", "discovery", "affinity"):
        for _ in range(n_each):
            rows.append(
                {
                    "release_id": i,
                    "master_id": 1000 + i,
                    "artist_ids": f"[{i}]",
                    "artists": [f"A{i}"],
                    "label_ids": f"[{5000 + i}]",
                    "labels": [f"L{i}"],
                    "title": f"T{i}",
                    "bucket": bucket,
                    "affinity_score": 1.0 if bucket == "affinity" else 0.0,
                    "style_match_count": 3 if bucket == "discovery" else 0,
                    "preference_match_count": 2 if bucket == "preference" else 0,
                }
            )
            i += 1
    return pd.DataFrame(rows)


def test_preference_bucket_gets_its_quota():
    """Wizard picks get a reserved share without crowding out the others."""
    config = _minimal_config()
    config.score.top_n_export = 100
    config.score.max_per_artist = 10
    config.score.max_per_label = 10
    config.discover.discovery_pool_fraction = 0.5

    out = select_recommendations(_three_bucket_frame(100), config)
    counts = out["bucket"].value_counts().to_dict()
    assert len(out) == 100
    # Even three-way split; affinity absorbs the rounding remainder.
    assert counts == {"affinity": 34, "discovery": 33, "preference": 33}


def test_preference_bucket_absent_leaves_two_way_split():
    """No wizard picks: affinity keeps the slots preference would have taken."""
    config = _minimal_config()
    config.score.top_n_export = 10
    config.score.max_per_artist = 10
    config.score.max_per_label = 10
    config.discover.discovery_pool_fraction = 0.5

    out = select_recommendations(_bucketed_frame(20, 20), config)
    counts = out["bucket"].value_counts().to_dict()
    assert len(out) == 10
    assert counts == {"affinity": 5, "discovery": 5}


def test_thin_preference_pool_backfills():
    """A preference pool smaller than its quota doesn't shrink the total."""
    config = _minimal_config()
    config.score.top_n_export = 100
    config.score.max_per_artist = 10
    config.score.max_per_label = 10
    config.discover.discovery_pool_fraction = 0.5

    df = _three_bucket_frame(100)
    # only 3 preference rows survive against a quota of 33
    df = df[(df.bucket != "preference") | (df.release_id < 3)].reset_index(drop=True)

    out = select_recommendations(df, config)
    counts = out["bucket"].value_counts().to_dict()
    assert len(out) == 100, "shortfall must be backfilled from the other pools"
    assert counts["preference"] == 3


def test_bucket_caps_shared_across_buckets():
    """An artist appearing in both buckets can't get a slot in each."""
    config = _minimal_config()
    config.score.top_n_export = 10
    config.score.max_per_artist = 1
    config.score.max_per_label = 10
    config.discover.discovery_pool_fraction = 0.5

    df = pd.DataFrame(
        [
            {
                "release_id": 1, "master_id": 11, "artist_ids": "[7]",
                "artists": ["Shared"], "label_ids": "[100]", "labels": ["L1"],
                "title": "A", "bucket": "affinity",
                "affinity_score": 5.0, "style_match_count": 0,
            },
            {
                "release_id": 2, "master_id": 22, "artist_ids": "[7]",
                "artists": ["Shared"], "label_ids": "[200]", "labels": ["L2"],
                "title": "B", "bucket": "discovery",
                "affinity_score": 0.0, "style_match_count": 3,
            },
        ]
    )
    out = select_recommendations(df, config)
    assert len(out) == 1, "max_per_artist=1 must bind across both buckets"
    assert out.iloc[0]["release_id"] == 1


def test_is_various_only_flags_all_various_credits() -> None:
    from discogs_recommender.recommend.score import _is_various

    assert _is_various('["Various"]')
    assert _is_various(["Various Artists"])
    assert not _is_various('["Various", "Surgeon"]')
    assert not _is_various("[]")  # no artist data is not a compilation
    assert not _is_various(None)


@pytest.mark.parametrize(
    ("available", "total", "share", "expected"),
    [
        # 3 criteria: 50% to full matches, the rest split across 2 and 1.
        ({3: 100, 2: 100, 1: 100}, 20, 0.5, {3: 10, 2: 5, 1: 5}),
        # Odd remainder goes to the higher partial tier.
        ({3: 100, 2: 100, 1: 100}, 11, 0.5, {3: 6, 2: 3, 1: 2}),
        # A thin tier passes its leftover up to the highest tier with room.
        ({3: 100, 2: 1, 1: 100}, 20, 0.5, {3: 14, 2: 1, 1: 5}),
        # Only one tier present: it takes everything.
        ({2: 100}, 20, 0.5, {2: 20}),
        # share=1.0 is strict match-count order...
        ({2: 100, 1: 100}, 20, 1.0, {2: 20, 1: 0}),
        # ...which still falls through to partials once full matches run out.
        ({2: 5, 1: 100}, 20, 1.0, {2: 5, 1: 15}),
        # Not enough rows anywhere: take what exists.
        ({2: 3, 1: 2}, 20, 0.5, {2: 3, 1: 2}),
        ({}, 20, 0.5, {}),
    ],
)
def test_preference_tier_quotas(available, total, share, expected) -> None:
    from discogs_recommender.recommend.score import preference_tier_quotas

    assert preference_tier_quotas(available, total, share) == expected


def test_preference_picks_span_match_tiers() -> None:
    """Score must not fill the preference quota top-down by match count."""
    config = _minimal_config()
    config.score.top_n_export = 30  # 10 per bucket
    config.discover.preference_full_match_share = 0.5
    df = _three_bucket_frame(100)
    pref = df["bucket"] == "preference"
    # First 50 preference rows match 3 criteria, the next 50 match 1.
    tiers = [3] * 50 + [1] * 50
    df.loc[pref, "preference_match_count"] = tiers

    out = select_recommendations(df, config)
    picked = out[out["bucket"] == "preference"]["preference_match_count"].tolist()

    assert picked == [3] * 5 + [1] * 5


def test_drop_already_seen_skips_shown_and_scored(tmp_path) -> None:
    import numpy as np
    from discogs_recommender.audio.embed import save_embedding_cache
    from discogs_recommender.recommend.score import _drop_already_seen

    config = _minimal_config()
    config.paths.exports_dir = tmp_path / "exports"
    config.paths.candidate_embeddings_cache = tmp_path / "cache.npz"
    (tmp_path / "exports" / "top10").mkdir(parents=True)
    pd.DataFrame({"release_id": [1]}).to_csv(tmp_path / "exports/top10/top10_v1.csv", index=False)
    save_embedding_cache(config.paths.candidate_embeddings_cache, {2: np.ones((1, 4), dtype=np.float32)})
    df = pd.DataFrame({"release_id": [1, 2, 3]})

    assert list(_drop_already_seen(df, config)["release_id"]) == [3]
    config.score.skip_audio_scored = False
    assert list(_drop_already_seen(df, config)["release_id"]) == [2, 3]
    config.score.exclude_previously_shown = False
    assert list(_drop_already_seen(df, config)["release_id"]) == [1, 2, 3]


def test_screened_only_releases_count_as_already_scored(tmp_path) -> None:
    import numpy as np
    from discogs_recommender.audio.embed import save_embedding_cache
    from discogs_recommender.recommend.score import _drop_already_seen

    config = _minimal_config()
    config.paths.exports_dir = tmp_path / "exports"
    config.paths.candidate_embeddings_cache = tmp_path / "full.npz"
    save_embedding_cache(tmp_path / "candidate_screen_cache.npz", {5: np.ones((1, 4), dtype=np.float32)})
    df = pd.DataFrame({"release_id": [5, 6]})
    assert list(_drop_already_seen(df, config)["release_id"]) == [6]


def test_other_pressings_of_shown_records_are_dropped(tmp_path) -> None:
    import sqlite3
    from discogs_recommender.recommend.score import _drop_already_seen

    config = _minimal_config()
    config.paths.exports_dir = tmp_path / "exports"
    config.paths.candidate_embeddings_cache = tmp_path / "full.npz"
    config.score.skip_audio_scored = False
    (tmp_path / "exports" / "top10").mkdir(parents=True)
    pd.DataFrame({"release_id": [10341], "artists": ['["Mr. C", "Robert Owens"]'],
                  "title": ["A Thing Called Love"]}).to_csv(tmp_path / "exports/top10/top10_v15.csv", index=False)
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE release (id INTEGER, master_id INTEGER)")
    conn.executemany("INSERT INTO release VALUES (?, ?)", [(10341, 555)])
    df = pd.DataFrame({
        "release_id": [1609784, 2, 3, 4],
        "master_id": [555, 777, None, None],
        "artists": ['["Mr. C"]', '["Someone"]', '["Mr. C"]', '["Other"]'],
        "title": ["A Thing Called Love (Remix)", "Different", "A Thing Called Love", "New One"],
    })
    out = _drop_already_seen(df, config, conn)
    # 1609784: same master; 3: no master but same first artist + title.
    assert list(out["release_id"]) == [2, 4]


def test_blank_names_never_count_as_the_same_record() -> None:
    from discogs_recommender.recommend.score import _name_work_key

    assert _name_work_key("[]", "") is None
    assert _name_work_key('["Mr. C"]', None) is None
    assert _name_work_key('["Mr. C"]', "A Thing Called Love!") == _name_work_key('["MR C"]', "a thing called love")
