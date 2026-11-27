"""Tests for the per-track candidate embedding cache."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from discogs_recommender.audio.embed import load_embedding_cache, save_embedding_cache


def test_cache_round_trips_per_track_embeddings(tmp_path: Path) -> None:
    path = tmp_path / "cache.npz"
    original = {
        7: np.arange(6, dtype=np.float32).reshape(3, 2),  # three tracks
        9: np.array([[1.0, 2.0]], dtype=np.float32),  # one track
    }
    save_embedding_cache(path, original)
    loaded = load_embedding_cache(path)
    assert set(loaded) == {7, 9}
    np.testing.assert_array_equal(loaded[7], original[7])
    np.testing.assert_array_equal(loaded[9], original[9])


def test_old_one_vector_per_release_cache_is_discarded(tmp_path: Path) -> None:
    """The old layout averaged tracks away; it can't be split back, so it
    must be rebuilt rather than read as single-track releases.
    """
    path = tmp_path / "cache.npz"
    np.savez(path, release_ids=np.array([7, 9]), embeddings=np.ones((2, 4), dtype=np.float32))
    assert load_embedding_cache(path) == {}


def test_missing_cache_is_empty(tmp_path: Path) -> None:
    assert load_embedding_cache(tmp_path / "nope.npz") == {}
