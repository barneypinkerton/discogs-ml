"""Tests for audio_rank's fallback behaviour when embeddings are unavailable."""

from __future__ import annotations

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
import discogs_recommender.audio.rank as rank_module


def _minimal_config(tmp_path: Path) -> AppConfig:
    paths = PathsConfig(
        data_root=tmp_path,
        db_path=tmp_path / "db.sqlite",
        embeddings_dir=tmp_path / "embeddings",
        collection_embeddings=tmp_path / "c.npz",
        candidate_embeddings_cache=tmp_path / "candidate_cache.npz",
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
        discover=DiscoverConfig(),
        score=ScoreConfig(),
        audio=AudioConfig(top_n_final=2),
    )


def _stub_no_embeddings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Audio was 'downloaded' for release 1, but embedding it failed entirely."""
    monkeypatch.setattr(
        rank_module,
        "fetch_and_download",
        lambda release_ids, cfg, client=None: ({1: [tmp_path / "1_t0.wav"]}, {1: ["https://youtu.be/x"]}),
    )
    monkeypatch.setattr(rank_module, "load_embedding_cache", lambda path: {})
    monkeypatch.setattr(rank_module, "compute_candidate_embeddings", lambda to_embed, model: {})
    monkeypatch.setattr(rank_module, "save_embedding_cache", lambda path, cache: None)


def _stub_have_want(monkeypatch: pytest.MonkeyPatch, counts: dict[int, tuple]) -> None:
    """Stub the Discogs lookup so the caps are exercised without network I/O."""
    monkeypatch.setattr(
        rank_module,
        "_release_have_want",
        lambda client, rid, master_id: counts.get(int(rid), (None, None, "")),
    )


def test_audio_rank_falls_back_to_pool_order_when_no_embeddings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If every candidate fails to embed, audio_rank must fall back to the
    head of the input rather than crashing on an empty dict.
    """
    config = _minimal_config(tmp_path)
    df = pd.DataFrame(
        {
            "release_id": [1, 2, 3],
            "title": ["A", "B", "C"],
            "affinity_score": [3.0, 2.0, 1.0],
        }
    )

    _stub_no_embeddings(tmp_path, monkeypatch)
    # Counts unknown for every release: unknown must never exclude a row.
    _stub_have_want(monkeypatch, {})

    out = rank_module.audio_rank(df, config)

    assert list(out["release_id"]) == [1, 2]
    assert "audio_sim" not in out.columns


def test_have_want_caps_skip_over_exposed_releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Releases above the have/want caps are skipped, and the walk continues
    further down the pool until top_n_final rows pass.
    """
    config = _minimal_config(tmp_path)
    config.audio.max_have_count = 600
    config.audio.max_want_count = 600
    df = pd.DataFrame(
        {
            "release_id": [1, 2, 3, 4],
            "title": ["A", "B", "C", "D"],
            "affinity_score": [4.0, 3.0, 2.0, 1.0],
        }
    )

    _stub_no_embeddings(tmp_path, monkeypatch)
    _stub_have_want(
        monkeypatch,
        {
            1: (5000, 100, ""),   # too many haves -> skipped
            2: (100, 9000, ""),   # too many wants -> skipped
            3: (50, 40, ""),      # passes
            4: (10, 5, ""),       # passes
        },
    )

    out = rank_module.audio_rank(df, config)

    assert list(out["release_id"]) == [3, 4]
    assert list(out["have_count"]) == [50, 10]
    assert list(out["want_count"]) == [40, 5]


def test_have_want_caps_skipped_without_api_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No Discogs token: degrade to the top-N by rank instead of crashing."""
    config = _minimal_config(tmp_path)
    config.discogs.user_token = ""
    df = pd.DataFrame(
        {
            "release_id": [1, 2, 3],
            "title": ["A", "B", "C"],
            "affinity_score": [3.0, 2.0, 1.0],
        }
    )

    _stub_no_embeddings(tmp_path, monkeypatch)

    out = rank_module.audio_rank(df, config)

    assert list(out["release_id"]) == [1, 2]


def test_history_uses_newest_versions_numerically(tmp_path: Path) -> None:
    """top10_v10 is newer than top10_v9, even though it sorts first as text."""
    top10_dir = tmp_path / "top10"
    top10_dir.mkdir()
    for v in (1, 2, 9, 10):
        pd.DataFrame({"release_id": [v]}).to_csv(top10_dir / f"top10_v{v}.csv", index=False)

    assert rank_module._load_recent_recommendation_ids(tmp_path, 2) == {9, 10}
    assert rank_module._next_top10_path(tmp_path).name == "top10_v11.csv"


# ── Per-track scoring and the collection-percentile floor ────────────────────

import numpy as np  # noqa: E402


def test_release_score_averages_track_scores_not_embeddings() -> None:
    centroids = np.array([[1.0, 0.0]])
    tracks = np.array([[1.0, 0.0], [0.0, 1.0]])  # track scores 1.0 and 0.0
    assert rank_module._release_score(tracks, centroids) == pytest.approx(0.5)
    # Scoring the averaged embedding instead would give cos 45° ≈ 0.707.


def test_score_does_not_rise_with_number_of_tracks() -> None:
    """The bug this replaces: averaging embeddings first made a 6-track
    release outscore 1-track releases built from the very same tracks.
    """
    rng = np.random.default_rng(0)
    tracks = rng.normal(size=(300, 16)) + 1.5  # a cloud around a shared direction
    centroids = tracks.mean(axis=0, keepdims=True)

    def typical(k: int, *, old: bool) -> float:
        scores = []
        for _ in range(500):
            picked = tracks[rng.choice(len(tracks), k, replace=False)]
            if old:
                scores.append(rank_module._track_scores(picked.mean(axis=0), centroids)[0])
            else:
                scores.append(rank_module._release_score(picked, centroids))
        return float(np.mean(scores))

    assert typical(6, old=True) - typical(1, old=True) > 0.05  # old method inflates
    assert typical(6, old=False) == pytest.approx(typical(1, old=False), abs=0.01)


def test_own_track_scores_leave_the_track_out() -> None:
    embs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    labels = np.zeros(3, dtype=int)
    centroids = embs.mean(axis=0, keepdims=True)
    scores = rank_module._leave_one_out_scores(embs, labels, centroids)
    # Track [1, 0] vs the mean of the other two ([0.5, 1.0]): cos = 0.5/√1.25.
    expected_first = 0.5 / np.sqrt(1.25)
    assert expected_first == pytest.approx(min(scores), abs=1e-6)
    # Leaving a track out never makes it score higher than when it's
    # included (equal for [1, 1], which points the same way either way).
    self_included = rank_module._track_scores(embs, centroids)
    assert np.all(scores <= np.sort(self_included) + 1e-6)
    assert scores.sum() < self_included.sum()


def test_lone_track_in_a_cluster_is_scored_against_other_clusters() -> None:
    embs = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)
    labels = np.array([0, 0, 1])
    centroids = np.stack([embs[:2].mean(axis=0), embs[2]])
    scores = rank_module._leave_one_out_scores(embs, labels, centroids)
    assert len(scores) == 3
    assert np.all(scores < 0.999)  # the lone track never matches itself


def test_collection_percentile() -> None:
    own = np.array([0.1, 0.2, 0.3, 0.4])
    assert rank_module._collection_percentile(0.05, own) == 0
    assert rank_module._collection_percentile(0.25, own) == 50
    assert rank_module._collection_percentile(0.9, own) == 100


def _audio_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, floor: float) -> AppConfig:
    """Collection points along x; release 1 sounds like it, release 2 doesn't,
    release 3 has no audio.
    """
    config = _minimal_config(tmp_path)
    config.audio.n_clusters = 1
    config.audio.top_n_final = 3
    config.audio.min_collection_percentile = floor
    rng = np.random.default_rng(1)
    own = np.column_stack([np.ones(40), rng.normal(0, 0.3, 40)]).astype(np.float32)
    np.savez(config.paths.collection_embeddings, embeddings=own)

    candidates = {
        1: np.array([[1.0, 0.05], [1.0, -0.05]], dtype=np.float32),
        2: np.array([[0.2, 1.0]], dtype=np.float32),
    }
    monkeypatch.setattr(
        rank_module,
        "fetch_and_download",
        lambda release_ids, cfg, client=None: (
            {rid: [tmp_path / f"{rid}.wav"] for rid in candidates},
            {},
        ),
    )
    monkeypatch.setattr(rank_module, "load_embedding_cache", lambda path: {})
    monkeypatch.setattr(rank_module, "compute_candidate_embeddings", lambda to_embed, model: candidates)
    monkeypatch.setattr(rank_module, "save_embedding_cache", lambda path, cache: None)
    _stub_have_want(monkeypatch, {})
    return config


def _pool() -> pd.DataFrame:
    return pd.DataFrame({"release_id": [3, 2, 1], "title": ["C", "B", "A"]})


def test_audio_floor_drops_weak_matches_and_releases_without_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _audio_fixture(tmp_path, monkeypatch, floor=25)
    out = rank_module.audio_rank(_pool(), config)
    assert list(out["release_id"]) == [1]  # short list rather than padding
    assert out.loc[0, "audio_percentile"] >= 25


def test_audio_floor_of_zero_keeps_everything_ranked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _audio_fixture(tmp_path, monkeypatch, floor=0)
    out = rank_module.audio_rank(_pool(), config)
    assert list(out["release_id"]) == [1, 2, 3]  # no-audio release last
    assert pd.isna(out.loc[2, "audio_sim"])
