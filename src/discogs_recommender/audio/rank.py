"""Re-rank top-100 metadata recommendations using audio embedding similarity."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from discogs_recommender.config import AppConfig
from discogs_recommender.profile.discogs_client import DiscogsClient
from discogs_recommender.profile.owned import valid_master_id
from discogs_recommender.audio.fetch import fetch_and_download
from discogs_recommender.audio.embed import (
    compute_candidate_embeddings,
    load_embedding_cache,
    save_embedding_cache,
)
from discogs_recommender.urls import discogs_release_url

logger = logging.getLogger(__name__)


def _load_profile_centroids(embeddings_path: Path, n_clusters: int = 1) -> np.ndarray:
    """Return profile centroids as a (k, dim) float32 array.

    When n_clusters=1 returns the mean centroid.
    When n_clusters>1 runs K-means on the raw per-track embeddings so each
    sub-genre cluster in the collection gets its own centroid. Candidates are
    then scored against the nearest one (max cosine similarity).
    """
    if not embeddings_path.is_file():
        raise FileNotFoundError(
            f"Collection embeddings not found at {embeddings_path}. "
            "Run the collection embedding step first to generate this file."
        )
    data = np.load(embeddings_path)
    embs = data["embeddings"].astype(np.float32) if "embeddings" in data else data[list(data.keys())[0]].astype(np.float32)

    k = min(n_clusters, len(embs))

    if k <= 1:
        centroid = np.mean(embs, axis=0, keepdims=True)
        logger.info("Single collection centroid (dim=%s, tracks=%s)", centroid.shape[1], len(embs))
        return centroid

    try:
        from sklearn.cluster import KMeans  # type: ignore[import]
    except ImportError as exc:
        raise ImportError("scikit-learn is required for multi-centroid mode") from exc

    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(embs)
    centroids = km.cluster_centers_.astype(np.float32)
    sizes = np.bincount(km.labels_).tolist()
    logger.info("K-means profile: %s clusters from %s tracks (sizes: %s)", k, len(embs), sizes)
    return centroids


def _max_cosine_similarity(emb: np.ndarray, centroids: np.ndarray) -> float:
    """Return the highest cosine similarity between emb and any centroid row."""
    emb_norm = np.linalg.norm(emb)
    if emb_norm == 0:
        return 0.0
    centroid_norms = np.linalg.norm(centroids, axis=1)
    valid = centroid_norms > 0
    if not np.any(valid):
        return 0.0
    sims = (centroids[valid] @ emb) / (centroid_norms[valid] * emb_norm)
    return float(np.max(sims))


def _make_client(config: AppConfig) -> DiscogsClient | None:
    """One response-caching client per run, shared by the video-URL and
    have/want lookups so a release fetched for one is free for the other.
    None when credentials are missing (callers degrade gracefully).
    """
    try:
        return DiscogsClient(config.discogs, cache_responses=True)
    except ValueError:
        return None


def _release_have_want(
    client: DiscogsClient, release_id: int, master_id: object
) -> tuple[float | None, float | None, str]:
    """Return (have, want, image_url) for a release, preferring master-level counts.

    Master-level counts describe how well-known the *work* is across every
    pressing, which is what the caps are really about — a rare repress of a
    famous track shouldn't read as underground just because that pressing is.
    """
    have = want = None
    image_url = ""
    try:
        data = client.get(
            f"https://api.discogs.com/releases/{release_id}", what=f"release_{release_id}"
        )
        community = data.get("community") or {}
        have, want = community.get("have"), community.get("want")
        images = data.get("images") or []
        if images:
            image_url = images[0].get("uri", "")
    except Exception as exc:
        logger.warning("Release %s lookup failed: %s", release_id, exc)
        return None, None, ""

    mid = valid_master_id(master_id)
    if mid:
        try:
            master = client.get(
                f"https://api.discogs.com/masters/{mid}", what=f"master_{mid}"
            )
            main_rid = master.get("main_release")
            if main_rid and int(main_rid) != release_id:
                main = client.get(
                    f"https://api.discogs.com/releases/{int(main_rid)}",
                    what=f"release_{int(main_rid)}",
                )
                main_community = main.get("community") or {}
                have = main_community.get("have", have)
                want = main_community.get("want", want)
        except Exception as exc:
            logger.debug("Master %s lookup failed: %s", mid, exc)

    return have, want, image_url


def select_within_have_want_caps(
    ranked: pd.DataFrame,
    config: AppConfig,
    client: DiscogsClient | None = None,
) -> pd.DataFrame:
    """Walk down *ranked* fetching have/want, keeping rows within the caps.

    Only fetches as far down the ranked list as needed to fill top_n_final,
    so a run costs a handful of API calls rather than one per pooled candidate.
    Releases whose counts can't be fetched are kept (unknown ≠ too popular).
    """
    ac = config.audio
    client = client or _make_client(config)
    if client is None:
        logger.warning(
            "Skipping have/want caps (DISCOGS_USER_TOKEN/DISCOGS_USERNAME not set); "
            "taking the top %s by rank instead",
            ac.top_n_final,
        )
        return ranked.head(ac.top_n_final).reset_index(drop=True)

    keep: list[pd.Series] = []
    checked = 0

    for _, row in ranked.iterrows():
        if len(keep) >= ac.top_n_final:
            break
        have, want, image_url = _release_have_want(
            client, int(row["release_id"]), row.get("master_id")
        )
        checked += 1
        if have is not None and have > ac.max_have_count:
            continue
        if want is not None and want > ac.max_want_count:
            continue
        row = row.copy()
        row["have_count"] = have
        row["want_count"] = want
        if image_url:
            row["image_url"] = image_url
        keep.append(row)

    logger.info(
        "have/want caps (have≤%s, want≤%s): %s kept after checking %s of %s ranked",
        ac.max_have_count, ac.max_want_count, len(keep), checked, len(ranked),
    )
    if len(keep) < ac.top_n_final:
        logger.warning(
            "Only %s releases passed the have/want caps (wanted %s) — the whole "
            "pool was exhausted; loosen max_have_count/max_want_count or widen "
            "score.top_n_export",
            len(keep), ac.top_n_final,
        )
    return pd.DataFrame(keep).reset_index(drop=True)


def audio_rank(
    df: pd.DataFrame,
    config: AppConfig,
    *,
    profile_path: Path | None = None,
) -> pd.DataFrame:
    """Take the top-100 recommendations and return the top-N refined by audio.

    Steps:
      1. Download audio for each release (yt-dlp from Discogs video URL).
      2. Compute EffNet embeddings.
      3. Score each candidate by cosine similarity to the collection centroid.
      4. Rank purely by that similarity and apply the have/want caps.

    Metadata signals are deliberately not blended in: each bucket's signal is
    on its own scale (and 0 outside its bucket), so blending would penalise
    whole buckets rather than weaker records.
    """
    ac = config.audio

    release_ids = df["release_id"].astype(int).tolist()
    client = _make_client(config)

    # Always fetch audio (skips download for already-cached files); ensures url_map is complete
    audio_paths, url_map = fetch_and_download(release_ids, config, client=client)

    if not audio_paths:
        logger.warning(
            "No audio downloaded; falling back to pool order for top-%s", ac.top_n_final
        )
        return select_within_have_want_caps(df, config, client)

    # Load persisted embedding cache; only run EffNet on releases not yet cached
    cache_path = config.paths.candidate_embeddings_cache
    emb_cache = load_embedding_cache(cache_path)
    to_embed = {rid: paths for rid, paths in audio_paths.items() if rid not in emb_cache}

    logger.info(
        "Embedding cache: %s hits, %s to embed (cache at %s)",
        len(audio_paths) - len(to_embed), len(to_embed), cache_path,
    )

    if to_embed:
        new_embeddings = compute_candidate_embeddings(to_embed, config.paths.effnet_model)
        emb_cache.update(new_embeddings)
        save_embedding_cache(cache_path, emb_cache)

    embeddings = {rid: emb_cache[rid] for rid in release_ids if rid in emb_cache}

    if not embeddings:
        logger.warning(
            "No embeddings available for any candidate; falling back to pool order for top-%s",
            ac.top_n_final,
        )
        return select_within_have_want_caps(df, config, client)

    active_profile = profile_path or config.paths.collection_embeddings
    if profile_path:
        logger.info("Using custom vibe profile: %s", profile_path)
    profile_centroids = _load_profile_centroids(active_profile, n_clusters=ac.n_clusters)

    # Verify dimension compatibility
    sample_emb = next(iter(embeddings.values()))
    if sample_emb.shape[0] != profile_centroids.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: candidate={sample_emb.shape[0]} "
            f"vs profile={profile_centroids.shape[1]}. "
            "Ensure you used the same EffNet model to build both."
        )

    df = df.copy()
    df["audio_sim"] = df["release_id"].map(
        lambda rid: _max_cosine_similarity(embeddings[int(rid)], profile_centroids)
        if int(rid) in embeddings
        else 0.0
    )

    n_audio = (df["audio_sim"] > 0).sum()
    logger.info(
        "Audio similarity computed for %s / %s releases", n_audio, len(df)
    )

    # No bucket quotas here — the best-sounding records win regardless of
    # which bucket they came from. Rank the whole pool by audio similarity
    # (stable, so releases without audio keep score's order among
    # themselves), then walk down it applying the have/want caps until
    # top_n_final releases pass.
    ranked = df.sort_values("audio_sim", ascending=False, kind="stable").reset_index(drop=True)
    top = select_within_have_want_caps(ranked, config, client)

    # Add convenience URL columns
    top["discogs_url"] = top["release_id"].map(discogs_release_url)
    top["youtube_url"] = top["release_id"].map(
        lambda rid: (url_map.get(int(rid)) or [""])[0]
    )

    logger.info("Audio-refined top %s selected", len(top))
    return top


_TOP10_VERSION_RE = re.compile(r"top10_v(\d+)\.csv")


def _versioned_top10_files(top10_dir: Path) -> list[tuple[int, Path]]:
    """Return ``(version, path)`` pairs sorted by version number.

    Sorting numerically matters: a plain filename sort puts top10_v10 before
    top10_v2.
    """
    found = []
    for path in top10_dir.glob("top10_v*.csv"):
        m = _TOP10_VERSION_RE.fullmatch(path.name)
        if m:
            found.append((int(m.group(1)), path))
    return sorted(found)


def _load_recent_recommendation_ids(exports_dir: Path, n_runs: int) -> set[int]:
    """Return release_ids that appeared in the last *n_runs* versioned top10 files."""
    if n_runs <= 0:
        return set()
    top10_dir = exports_dir / "top10"
    if not top10_dir.is_dir():
        return set()
    recent = [path for _, path in _versioned_top10_files(top10_dir)[-n_runs:]]
    seen: set[int] = set()
    for path in recent:
        try:
            df = pd.read_csv(path, usecols=["release_id"])
            seen.update(df["release_id"].dropna().astype(int).tolist())
        except Exception as exc:
            logger.debug("Could not read history file %s: %s", path, exc)
    return seen


def _next_top10_path(exports_dir: Path) -> Path:
    """Return the next versioned path, e.g. exports/top10/top10_v3.csv."""
    top10_dir = exports_dir / "top10"
    top10_dir.mkdir(parents=True, exist_ok=True)
    existing = _versioned_top10_files(top10_dir)
    next_v = existing[-1][0] + 1 if existing else 1
    return top10_dir / f"top10_v{next_v}.csv"


def run_audio_rank(config: AppConfig, *, force: bool = False, profile_path: Path | None = None) -> Path:
    """Read recommendations.csv, run audio ranking, write a versioned top10 CSV."""
    in_path = config.paths.recommendations_file

    if not in_path.is_file():
        raise FileNotFoundError(
            f"Recommendations not found at {in_path}. Run: python main.py score"
        )

    out_path = _next_top10_path(config.paths.exports_dir)

    df = pd.read_csv(in_path)
    logger.info("Loaded %s recommendations for audio ranking", len(df))

    n_history = config.audio.history_exclusion_runs
    if n_history > 0:
        recent_ids = _load_recent_recommendation_ids(config.paths.exports_dir, n_history)
        if recent_ids:
            before = len(df)
            df = df[~df["release_id"].astype(int).isin(recent_ids)].reset_index(drop=True)
            excluded = before - len(df)
            logger.info(
                "History exclusion (last %s runs): removed %s already-recommended releases "
                "(%s → %s candidates)",
                n_history, excluded, before, len(df),
            )
            if len(df) < config.audio.top_n_final:
                logger.warning(
                    "Only %s candidates remain after history exclusion — "
                    "reduce history_exclusion_runs or run score stage again",
                    len(df),
                )

    top = audio_rank(df, config, profile_path=profile_path)

    export_cols = [
        c for c in [
            "release_id", "bucket", "title", "artists", "labels", "styles",
            "country", "released", "affinity_score", "style_match_count", "preference_match_count",
            "audio_sim",
            "have_count", "want_count",
            "image_url", "discogs_url", "youtube_url",
        ]
        if c in top.columns
    ]
    top[export_cols].to_csv(out_path, index=False)
    logger.info("Wrote top %s audio-ranked recommendations to %s", len(top), out_path)
    return out_path
