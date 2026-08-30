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


def test_audio_rank_falls_back_to_metadata_when_no_embeddings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If every candidate fails to embed, audio_rank must fall back to the

    metadata-ranked head of the input rather than crashing on an empty dict.
    """
    config = _minimal_config(tmp_path)
    df = pd.DataFrame(
        {
            "release_id": [1, 2, 3],
            "title": ["A", "B", "C"],
            "score": [3.0, 2.0, 1.0],
        }
    )

    # Audio was "downloaded" for release 1, but embedding it failed entirely.
    monkeypatch.setattr(
        rank_module,
        "fetch_and_download",
        lambda release_ids, cfg: ({1: [tmp_path / "1_t0.wav"]}, {1: ["https://youtu.be/x"]}),
    )
    monkeypatch.setattr(rank_module, "load_embedding_cache", lambda path: {})
    monkeypatch.setattr(rank_module, "compute_candidate_embeddings", lambda to_embed, model: {})
    monkeypatch.setattr(rank_module, "save_embedding_cache", lambda path, cache: None)

    out = rank_module.audio_rank(df, config)

    assert list(out["release_id"]) == [1, 2]
    assert "audio_sim" not in out.columns
