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
    monkeypatch.setattr(rank_module, "compute_candidate_embeddings", lambda to_embed, model, **kw: {})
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
    monkeypatch.setattr(rank_module, "compute_candidate_embeddings", lambda to_embed, model, **kw: candidates)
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


def test_shrinkage_pulls_one_track_releases_hardest() -> None:
    rng = np.random.default_rng(2)
    # 30 releases: true quality varies a lot between releases, tracks vary within.
    scores = {
        rid: rng.normal(q, 0.08, size=n)
        for rid, (q, n) in enumerate(zip(rng.normal(0.65, 0.05, 30), [1, 6] * 15))
    }
    scores[999] = np.array([0.95])  # one lucky track
    scores[998] = np.full(6, 0.95)  # six consistently great tracks
    shrunk, k, prior = rank_module._shrink_release_scores(scores)
    assert k > 0
    # Same raw mean, but the six-track release keeps more of it.
    assert shrunk[998] > shrunk[999]
    assert prior < shrunk[999] < 0.95


def test_no_shrinkage_when_too_few_releases_to_estimate() -> None:
    scores = {1: np.array([0.9, 0.95]), 2: np.array([0.2])}
    shrunk, k, _ = rank_module._shrink_release_scores(scores)
    assert k == 0
    assert shrunk[1] == pytest.approx(0.925)


def test_review_list_lists_each_record_with_links(tmp_path: Path) -> None:
    top = pd.DataFrame({
        "release_id": [7], "artists": ['["Rithma"]'], "title": ["Water"],
        "labels": ['["Tweekin Records"]'], "released": ["1998-01-01"], "country": ["US"],
        "styles": ['["House", "Deep House"]'], "bucket": ["affinity"],
        "audio_percentile": [70.0], "audio_tracks": [3],
        "youtube_url": ["https://youtu.be/x"], "discogs_url": ["https://www.discogs.com/release/7"],
    })
    text = rank_module.write_review_list(top, tmp_path / "r.md").read_text()
    assert "## 1. Rithma – Water" in text
    assert "Tweekin Records · 1998 · US" in text
    assert "70% of your own tracks (3 tracks heard)" in text
    assert "[YouTube](https://youtu.be/x) · [Discogs](https://www.discogs.com/release/7)" in text


def test_review_list_says_so_when_empty(tmp_path: Path) -> None:
    text = rank_module.write_review_list(pd.DataFrame(), tmp_path / "r.md").read_text()
    assert "Nothing cleared the audio floor" in text


# ── B: two-stage screening ───────────────────────────────────────────────────

def test_excerpt_slices_joins_slices_spread_through_the_track() -> None:
    from discogs_recommender.audio.embed import excerpt_slices

    audio = np.arange(100, dtype=np.float32)  # 10 s at 10 Hz
    out = excerpt_slices(audio, [0.2, 0.5, 0.8], 1, sample_rate=10)
    assert list(out) == [*range(15, 25), *range(45, 55), *range(75, 85)]
    # Slices near the edges stay inside the track.
    edge = excerpt_slices(audio, [0.0, 1.0], 2, sample_rate=10)
    assert list(edge) == [*range(0, 20), *range(80, 100)]


def test_excerpt_slices_uses_whole_track_when_too_short_or_unset() -> None:
    from discogs_recommender.audio.embed import excerpt_slices

    audio = np.arange(100, dtype=np.float32)
    assert len(excerpt_slices(audio, [0.2, 0.5, 0.8], 4, sample_rate=10)) == 100  # 3x4 s > 10 s
    assert len(excerpt_slices(audio, None, 2)) == 100
    assert len(excerpt_slices(audio, [0.5], None)) == 100


def _two_stage_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, keep_audio: bool):
    """Releases 1-3 all sound like the collection on their excerpts, in that
    order; on full tracks release 2 turns out to be the best."""
    config = _minimal_config(tmp_path)
    config.audio.n_clusters = 1
    config.audio.top_n_final = 3
    config.audio.confirm_top_n = 2
    config.audio.min_collection_percentile = 0
    config.audio.keep_audio = keep_audio
    rng = np.random.default_rng(3)
    own = np.column_stack([np.ones(40), rng.normal(0, 0.3, 40)]).astype(np.float32)
    np.savez(config.paths.collection_embeddings, embeddings=own)

    excerpt = {1: [[1.0, 0.0]], 2: [[1.0, 0.1]], 3: [[1.0, 0.5]]}
    full = {1: [[1.0, 0.4]], 2: [[1.0, 0.0]], 3: [[1.0, 0.0]]}
    audio_files = {}
    for rid in excerpt:
        f = tmp_path / f"{rid}_t0.wav"
        f.write_bytes(b"x" * 10)
        audio_files[rid] = [f]
    calls: list = []

    def fake_embed(to_embed, model, *, slice_centres=None, slice_s=None):
        calls.append(("excerpt" if slice_s else "full", sorted(to_embed)))
        src = excerpt if slice_s else full
        return {rid: np.array(src[rid], dtype=np.float32) for rid in to_embed}

    monkeypatch.setattr(rank_module, "fetch_and_download", lambda ids, cfg, client=None: (audio_files, {}))
    monkeypatch.setattr(rank_module, "compute_candidate_embeddings", fake_embed)
    _stub_have_want(monkeypatch, {})
    return config, calls, audio_files


def test_screening_confirms_only_the_shortlist_on_full_tracks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, calls, _ = _two_stage_fixture(tmp_path, monkeypatch, keep_audio=False)
    pool = pd.DataFrame({"release_id": [1, 2, 3], "title": ["A", "B", "C"]})
    out = rank_module.audio_rank(pool, config)

    assert calls == [("excerpt", [1, 2, 3]), ("full", [1, 2])]  # 3 missed the shortlist
    # Final order comes from the full-track scores, not the screen.
    assert list(out["release_id"][:2]) == [2, 1]
    assert pd.isna(out.loc[out.release_id == 3, "audio_score"]).all()


def test_audio_is_deleted_after_embedding_unless_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = pd.DataFrame({"release_id": [1, 2, 3], "title": ["A", "B", "C"]})
    config, _, files = _two_stage_fixture(tmp_path, monkeypatch, keep_audio=False)
    rank_module.audio_rank(pool, config)
    assert not any(f.exists() for paths in files.values() for f in paths)

    keep_dir = tmp_path / "keep"
    keep_dir.mkdir()
    config, _, files = _two_stage_fixture(keep_dir, monkeypatch, keep_audio=True)
    rank_module.audio_rank(pool, config)
    assert all(f.exists() for paths in files.values() for f in paths)


def test_already_scored_releases_are_not_re_embedded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, calls, _ = _two_stage_fixture(tmp_path, monkeypatch, keep_audio=True)
    pool = pd.DataFrame({"release_id": [1, 2, 3], "title": ["A", "B", "C"]})
    rank_module.audio_rank(pool, config)
    calls.clear()
    rank_module.audio_rank(pool, config)  # caches on disk now hold everything needed
    assert calls == []


def test_review_lists_from_the_same_day_do_not_overwrite(tmp_path: Path) -> None:
    from datetime import date as _date

    day = _date(2026, 11, 27)
    first = rank_module._next_review_path(tmp_path, day)
    assert first.name == "review_2026-11-27.md"
    first.write_text("morning")
    second = rank_module._next_review_path(tmp_path, day)
    assert second.name == "review_2026-11-27_2.md"
    second.write_text("afternoon")
    assert rank_module._next_review_path(tmp_path, day).name == "review_2026-11-27_3.md"


# ── Want/have demand ─────────────────────────────────────────────────────────

def test_want_have_demand() -> None:
    assert rank_module.want_have_demand(75, 300) == pytest.approx(np.log2(301 / 76))  # ~+2
    assert rank_module.want_have_demand(300, 75) == pytest.approx(-np.log2(301 / 76))
    assert rank_module.want_have_demand(None, 300) == 0  # unknown is neutral
    assert rank_module.want_have_demand(0, 10_000) == 3  # clipped
    assert rank_module.want_have_demand(10, 10) == 0


def _demand_pool() -> pd.DataFrame:
    # 1 sounds slightly better; 2 is far more wanted than owned; 3 has no counts.
    return pd.DataFrame({
        "release_id": [1, 2, 3], "title": ["A", "B", "C"],
        "audio_percentile": [60.0, 55.0, 58.0],
    })


def test_wanted_records_outrank_slightly_better_sounding_owned_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _minimal_config(tmp_path)
    config.audio.top_n_final = 3
    config.audio.want_have_weight = 10
    _stub_have_want(monkeypatch, {1: (400, 100, ""), 2: (50, 400, "")})  # (have, want, image)
    out = rank_module.select_within_have_want_caps(_demand_pool(), config)
    # 2: 55 + 10*log2(401/51) ≈ 84.7; 3: 58 (neutral); 1: 60 - 10*log2(401/101) ≈ 40.1
    assert list(out["release_id"]) == [2, 3, 1]
    assert out.loc[0, "want_have_ratio"] == pytest.approx(round(401 / 51, 2))


def test_zero_weight_keeps_audio_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _minimal_config(tmp_path)
    config.audio.top_n_final = 3
    config.audio.want_have_weight = 0
    _stub_have_want(monkeypatch, {1: (400, 100, ""), 2: (50, 400, "")})
    out = rank_module.select_within_have_want_caps(_demand_pool(), config)
    assert list(out["release_id"]) == [1, 2, 3]


def test_want_cap_off_by_default_keeps_heavily_wanted_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _minimal_config(tmp_path)
    config.audio.top_n_final = 3
    assert config.audio.max_want_count == 0
    _stub_have_want(monkeypatch, {1: (100, 50, ""), 2: (50, 5000, "")})  # 2 is wanted by 5,000
    out = rank_module.select_within_have_want_caps(_demand_pool(), config)
    assert out.loc[0, "release_id"] == 2


def test_have_cap_still_applies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _minimal_config(tmp_path)
    config.audio.top_n_final = 3
    config.audio.max_have_count = 600
    _stub_have_want(monkeypatch, {1: (5000, 9000, ""), 2: (50, 400, "")})  # 1 owned by 5,000
    out = rank_module.select_within_have_want_caps(_demand_pool(), config)
    assert 1 not in set(out["release_id"])


def test_caps_still_apply_after_demand_reranking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _minimal_config(tmp_path)
    config.audio.top_n_final = 3
    config.audio.max_want_count = 300
    _stub_have_want(monkeypatch, {1: (400, 100, ""), 2: (50, 400, "")})  # 2 exceeds the want cap
    out = rank_module.select_within_have_want_caps(_demand_pool(), config)
    assert 2 not in set(out["release_id"])
