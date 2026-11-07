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
        csv_dir=tmp_path / "csv",
        db_path=tmp_path / "db.sqlite",
        labels_xml=tmp_path / "labels.xml",
        catalog_dir=tmp_path / "catalog",
        label_data_file=tmp_path / "label_data.json",
        label_family_file=tmp_path / "label_family.json",
        embeddings_dir=tmp_path / "embeddings",
        collection_embeddings=tmp_path / "c.npz",
        candidate_embeddings_cache=tmp_path / "candidate_cache.npz",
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
        discover=DiscoverConfig(),
        score=ScoreConfig(),
        audio=AudioConfig(top_n_final=2),
    )


def _stub_no_embeddings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Audio was 'downloaded' for release 1, but embedding it failed entirely."""
    monkeypatch.setattr(
        rank_module,
        "fetch_and_download",
        lambda release_ids, cfg: ({1: [tmp_path / "1_t0.wav"]}, {1: ["https://youtu.be/x"]}),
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
