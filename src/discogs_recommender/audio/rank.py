"""Rank the shortlist by how it sounds (plus want/have demand) and pick the final list."""

from __future__ import annotations

import json
import logging
import re
from datetime import date
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from discogs_recommender.config import AppConfig
from discogs_recommender.profile.discogs_client import DiscogsClient
from discogs_recommender.profile.owned import valid_master_id
from discogs_recommender.audio.fetch import delete_audio, fetch_and_download
from discogs_recommender.audio.embed import (
    compute_candidate_embeddings,
    load_embedding_cache,
    save_embedding_cache,
)
from discogs_recommender.report.review_email import release_year
from discogs_recommender.urls import discogs_release_url

logger = logging.getLogger(__name__)


@dataclass
class TasteProfile:
    """Taste clusters from your own tracks, plus how your own tracks score.

    *own_scores* (sorted ascending) is the yardstick that makes a candidate's
    score meaningful: "sounds more like my collection than X% of my own
    tracks" instead of a bare cosine whose baseline nobody knows.
    """

    centroids: np.ndarray  # (k, dim)
    own_scores: np.ndarray  # (n_tracks,) sorted ascending



def _unit(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norms == 0, 1.0, norms)


def _track_scores(tracks: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Cosine similarity of each track to its nearest taste cluster."""
    return (_unit(np.atleast_2d(tracks)) @ _unit(centroids).T).max(axis=1)


def _release_score(tracks: np.ndarray, centroids: np.ndarray) -> float:
    """Score each track separately, then average the scores.

    Not the score of the averaged embedding: averaging embeddings pulls them
    towards the centre of the profile, so that version rises with the number
    of tracks a release has on YouTube (measured on this collection: 0.74 for
    one track vs 0.87 for six, the same records). Averaging per-track scores
    keeps one-track and six-track releases on the same scale.
    """
    return float(_track_scores(tracks, centroids).mean())


# A cap so one odd run can't flatten everything. With too few releases to
# estimate either the pull strength or the run mean, no shrinking is done:
# a mean of two or three releases is no better a prior than the scores.
_MIN_RELEASES_TO_SHRINK = 5
_MAX_SHRINK_TRACKS = 10.0


def _shrink_release_scores(
    track_scores: dict[int, np.ndarray],
) -> tuple[dict[int, float], float, float]:
    """Pull each release's mean track score towards the run's overall mean,
    harder the fewer tracks it rests on.

    A one-track average is a noisy estimate (on this collection its
    percentile varies ~1.6x as much as a 3-4 track release's), so ranking on
    raw averages lets lucky one-track releases crowd the top — they were 26%
    of candidates but 40% of the final 20. This is the standard empirical-
    Bayes fix: shrunk = (n*mean + k*prior) / (n + k), where k = within-
    release track variance / between-release variance, estimated from this
    run. Returns (release_id -> shrunk score, k, prior).
    """
    means = {rid: float(s.mean()) for rid, s in track_scores.items()}
    counts = {rid: len(s) for rid, s in track_scores.items()}
    prior = float(np.mean(np.concatenate(list(track_scores.values()))))

    multi = [s for s in track_scores.values() if len(s) >= 2]
    k = 0.0
    if len(multi) >= _MIN_RELEASES_TO_SHRINK and len(means) >= _MIN_RELEASES_TO_SHRINK:
        within = float(np.mean([s.var(ddof=1) for s in multi]))
        noise = float(np.mean([within / counts[r] for r in means]))
        between = float(np.var(list(means.values()), ddof=1)) - noise
        k = _MAX_SHRINK_TRACKS if between <= 0 else min(within / between, _MAX_SHRINK_TRACKS)
    return _apply_shrink(track_scores, k, prior), k, prior


def _apply_shrink(
    track_scores: dict[int, np.ndarray], k: float, prior: float
) -> dict[int, float]:
    return {
        rid: (len(s) * float(s.mean()) + k * prior) / (len(s) + k)
        for rid, s in track_scores.items()
    }


def _leave_one_out_scores(
    embs: np.ndarray, labels: np.ndarray, centroids: np.ndarray
) -> np.ndarray:
    """Score each of your own tracks the way a candidate is scored, with the
    track itself removed from its cluster's average (otherwise every track
    partly matches itself and the yardstick is too generous, most of all for
    small clusters). A track alone in its cluster is scored against the
    other clusters only.
    """
    sims = _unit(embs) @ _unit(centroids).T  # (n, k)
    sizes = np.bincount(labels, minlength=len(centroids)).astype(np.float32)
    n_own = sizes[labels]
    multi = n_own > 1
    loo = np.zeros_like(embs)
    loo[multi] = (
        n_own[multi, None] * centroids[labels[multi]] - embs[multi]
    ) / (n_own[multi, None] - 1)
    own_sim = (_unit(embs) * _unit(loo)).sum(axis=1)
    rows = np.arange(len(embs))
    sims[rows, labels] = np.where(multi, own_sim, -np.inf)
    scores = sims.max(axis=1)
    return np.sort(scores[np.isfinite(scores)])


def _load_taste_profile(embeddings_path: Path, n_clusters: int = 1) -> TasteProfile:
    """Build taste clusters from per-track embeddings and score your own tracks.

    n_clusters=1 is one overall centroid; more runs K-means so each corner of
    the collection gets its own centroid, and every track (yours or a
    candidate's) is scored against its nearest one.
    """
    if not embeddings_path.is_file():
        raise FileNotFoundError(
            f"Collection embeddings not found at {embeddings_path}. "
            "Run the collection embedding step first to generate this file."
        )
    data = np.load(embeddings_path)
    key = "embeddings" if "embeddings" in data else list(data.keys())[0]
    embs = data[key].astype(np.float32)

    k = min(n_clusters, len(embs))
    if k <= 1:
        labels = np.zeros(len(embs), dtype=int)
    else:
        try:
            from sklearn.cluster import KMeans  # type: ignore[import]
        except ImportError as exc:
            raise ImportError("scikit-learn is required for multi-centroid mode") from exc
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit(embs).labels_
    # Centroids as exact member means, so the leave-one-out maths is exact.
    present = np.unique(labels)
    labels = np.searchsorted(present, labels)
    centroids = np.stack([embs[labels == i].mean(axis=0) for i in range(len(present))])

    own_scores = _leave_one_out_scores(embs, labels, centroids)
    logger.info(
        "Taste profile: %s cluster(s) from %s tracks (sizes: %s); own-track "
        "scores p25/p50/p75 = %.3f / %.3f / %.3f",
        len(centroids), len(embs), np.bincount(labels).tolist(),
        *np.percentile(own_scores, [25, 50, 75]),
    )
    return TasteProfile(centroids=centroids.astype(np.float32), own_scores=own_scores)


def _collection_percentile(score: float, own_scores: np.ndarray) -> float:
    """Percentage of your own tracks that *score* beats (0–100)."""
    return 100.0 * np.searchsorted(own_scores, score, side="left") / len(own_scores)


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


# Demand is log2((want + 1) / (have + 1)), clipped so a handful of counts
# can't dominate: +-3 = eight times as wanted as owned, or the reverse.
_MAX_DEMAND = 3.0


def want_have_demand(have: float | None, want: float | None) -> float:
    """How much more a release is wanted than owned, in doublings (0 = level).

    0 when either count is unknown: missing counts are neutral, not a penalty.
    """
    if have is None or want is None or pd.isna(have) or pd.isna(want):
        return 0.0
    return float(np.clip(np.log2((want + 1) / (have + 1)), -_MAX_DEMAND, _MAX_DEMAND))


def _rank_by_demand(
    ranked: pd.DataFrame, config: AppConfig, client: DiscogsClient
) -> pd.DataFrame:
    """Fetch have/want for every row and re-rank by audio percentile plus a
    demand bonus: audio.want_have_weight points per doubling of want over have.

    Records that more people want than own are scarce and sought after;
    records everyone already has are the opposite. Only the confirmed
    shortlist reaches here (<= confirm_top_n rows), so fetching every row
    costs a couple of minutes of Discogs lookups at most.
    """
    rows = []
    for _, row in ranked.iterrows():
        have, want, image_url = _release_have_want(client, int(row["release_id"]), row.get("master_id"))
        row = row.copy()
        row["have_count"], row["want_count"] = have, want
        if image_url:
            row["image_url"] = image_url
        rows.append(row)
    out = pd.DataFrame(rows)
    demand = [want_have_demand(h, w) for h, w in zip(out["have_count"], out["want_count"])]
    out["want_have_ratio"] = [
        round((w + 1) / (h + 1), 2) if pd.notna(h) and pd.notna(w) else np.nan
        for h, w in zip(out["have_count"], out["want_count"])
    ]
    out["rank_score"] = out["audio_percentile"] + config.audio.want_have_weight * np.array(demand)
    logger.info(
        "Re-ranked %s releases by audio percentile + %.0f points per doubling of want over have",
        len(out), config.audio.want_have_weight,
    )
    return out.sort_values("rank_score", ascending=False, kind="stable").reset_index(drop=True)


def select_within_have_want_caps(
    ranked: pd.DataFrame,
    config: AppConfig,
    client: DiscogsClient | None = None,
) -> pd.DataFrame:
    """Walk down *ranked* fetching have/want, keeping rows within the caps.

    With audio.want_have_weight > 0 (and audio scores available), counts are
    fetched for every row first and the list re-ranked to favour records
    wanted more than owned (see _rank_by_demand). Otherwise it fetches only
    as far down the ranked list as needed to fill top_n_final.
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

    prefetched = ac.want_have_weight > 0 and "audio_percentile" in ranked.columns and not ranked.empty
    if prefetched:
        ranked = _rank_by_demand(ranked, config, client)

    keep: list[pd.Series] = []
    checked = 0

    for _, row in ranked.iterrows():
        if len(keep) >= ac.top_n_final:
            break
        if prefetched:
            have, want, image_url = row.get("have_count"), row.get("want_count"), row.get("image_url", "")
            have = None if pd.isna(have) else have
            want = None if pd.isna(want) else want
        else:
            have, want, image_url = _release_have_want(
                client, int(row["release_id"]), row.get("master_id")
            )
        checked += 1
        # A cap of 0 means no cap. The have cap keeps picks underground (few
        # owners); the want cap is off by default because demand is now a
        # reason to rank a record higher, not to drop it.
        if have is not None and ac.max_have_count > 0 and have > ac.max_have_count:
            continue
        if want is not None and ac.max_want_count > 0 and want > ac.max_want_count:
            continue
        row = row.copy()
        row["have_count"] = have
        row["want_count"] = want
        if isinstance(image_url, str) and image_url:
            row["image_url"] = image_url
        keep.append(row)

    logger.info(
        "have/want caps (have≤%s, want≤%s): %s kept after checking %s of %s ranked",
        ac.max_have_count or "off", ac.max_want_count or "off", len(keep), checked, len(ranked),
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
    """Take score's candidates and return the top-N refined by audio.

    Steps:
      1. Download up to max_videos_per_release tracks per release (yt-dlp).
      2. Screen: embed screen_slice_s-second slices of each track at
         screen_slice_positions (joined into one clip), and
         shortlist the best confirm_top_n releases.
      3. Confirm: embed the shortlist's full tracks, then delete the audio
         (unless keep_audio).
      4. Score each track against its nearest taste cluster and average the
         track scores per release, pulling releases with few tracks towards
         the run mean (see _shrink_release_scores); express it as a
         percentile of how your own tracks score.
      5. Drop releases below audio.min_profile_percentile, rank the rest
         by score, and apply the have/want caps.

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

    full_path = config.paths.candidate_embeddings_cache
    screen_path = config.paths.screen_cache_path()
    full_cache = load_embedding_cache(full_path)
    screen_cache = load_embedding_cache(screen_path)

    # ── Stage 1: screen every candidate on short excerpts ──────────────────
    # Embedding full tracks costs ~18 s per release, which is what limited
    # audio scoring to 100 of ~49k candidates. Three 20 s slices per track
    # (20/50/80% through, joined into one clip) rank releases almost exactly
    # like full tracks (rank agreement 0.990 on 100 releases) at ~2 s per
    # release, so they're used to pick a shortlist.
    to_screen = {
        rid: paths for rid, paths in audio_paths.items()
        if rid not in full_cache and rid not in screen_cache
    }
    logger.info(
        "Screening %s releases with audio (%s already scored; embedding %s on %s x %.0f s slices per track)",
        len(audio_paths), len(audio_paths) - len(to_screen), len(to_screen),
        len(ac.screen_slice_positions), ac.screen_slice_s,
    )
    if to_screen:
        screen_cache.update(
            compute_candidate_embeddings(
                to_screen,
                config.paths.effnet_model,
                slice_centres=ac.screen_slice_positions,
                slice_s=ac.screen_slice_s,
            )
        )
        save_embedding_cache(screen_path, screen_cache)

    # A release already scored on full tracks is screened on those.
    screened = {
        rid: full_cache[rid] if rid in full_cache else screen_cache[rid]
        for rid in release_ids
        if rid in full_cache or rid in screen_cache
    }
    if not screened:
        if not ac.keep_audio:
            delete_audio(audio_paths)
        logger.warning(
            "No embeddings available for any candidate; falling back to pool order for top-%s",
            ac.top_n_final,
        )
        return select_within_have_want_caps(df, config, client)

    active_profile = profile_path or config.paths.taste_profile
    if profile_path:
        logger.info("Using custom vibe profile: %s", profile_path)
    taste = _load_taste_profile(active_profile, n_clusters=ac.n_clusters)

    sample = np.atleast_2d(next(iter(screened.values())))
    if sample.shape[1] != taste.centroids.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: candidate={sample.shape[1]} "
            f"vs profile={taste.centroids.shape[1]}. "
            "Ensure you used the same EffNet model to build both."
        )

    screen_scores, _, _ = _shrink_release_scores(
        {rid: _track_scores(e, taste.centroids) for rid, e in screened.items()}
    )
    shortlist = sorted(screen_scores, key=screen_scores.get, reverse=True)[: ac.confirm_top_n]

    # ── Stage 2: confirm the shortlist on full tracks ──────────────────────
    # The excerpt noise mostly reshuffles releases that are already good, so
    # re-scoring the best few in full recovers full-track accuracy (it
    # disagreed on the top 20 for 7 of 20 releases).
    to_confirm = {
        rid: audio_paths[rid] for rid in shortlist
        if rid not in full_cache and rid in audio_paths
    }
    logger.info(
        "Shortlisted %s of %s screened releases; confirming %s on full tracks",
        len(shortlist), len(screened), len(to_confirm),
    )
    if to_confirm:
        full_cache.update(compute_candidate_embeddings(to_confirm, config.paths.effnet_model))
        save_embedding_cache(full_path, full_cache)

    if not ac.keep_audio:
        freed = delete_audio(audio_paths)
        logger.info("Deleted this run's audio (%.1f GB); embeddings are kept", freed / 1e9)

    embeddings = {rid: full_cache[rid] for rid in shortlist if rid in full_cache}
    if not embeddings:
        logger.warning(
            "No shortlisted release could be embedded in full; falling back to pool order for top-%s",
            ac.top_n_final,
        )
        return select_within_have_want_caps(df, config, client)

    # Shrinkage is estimated over every release ever scored on full tracks:
    # the shortlist alone is the best of the screen by construction, so its
    # own mean would be a biased prior.
    population = {rid: _track_scores(e, taste.centroids) for rid, e in full_cache.items()}
    _, k, prior = _shrink_release_scores(population)
    track_scores = {rid: population[rid] for rid in embeddings}
    shrunk = _apply_shrink(track_scores, k, prior)
    logger.info(
        "Few-track releases pulled towards the mean of %s fully scored releases (%.3f) "
        "with a weight of %.1f tracks",
        len(population), prior, k,
    )

    df = df.copy()
    if ac.min_profile_percentile > 0:
        # Only the confirmed shortlist competes for the final list.
        df = df[df["release_id"].astype(int).isin(set(shortlist))]

    def _pct(score: float) -> float:
        return round(_collection_percentile(score, taste.own_scores), 1)

    # NaN (not 0.0) for releases with no usable audio: 0.0 would read as a
    # measured, very poor match.
    rid_int = df["release_id"].astype(int)
    df["audio_tracks"] = rid_int.map(lambda r: len(track_scores[r]) if r in track_scores else 0)
    df["audio_sim"] = rid_int.map(lambda r: float(track_scores[r].mean()) if r in track_scores else np.nan)
    df["audio_score"] = rid_int.map(lambda r: shrunk.get(r, np.nan))
    df["audio_percentile"] = df["audio_score"].map(lambda s: np.nan if pd.isna(s) else _pct(s))
    raw_percentile = df["audio_sim"].map(lambda s: np.nan if pd.isna(s) else _pct(s))

    # Keep only releases that sound at least as much like the collection as
    # your own min_profile_percentile-th track. Ranking alone always fills
    # the list, however poor the matches; this lets a weak run come back
    # short instead. Releases with no audio can't be vouched for, so they're
    # out too (0 disables the floor and keeps them, ranked last).
    min_pct = ac.min_profile_percentile
    has_audio = df["audio_sim"].notna()
    if min_pct > 0:
        # Both the raw and the shrunk score must clear the floor: shrinking
        # pulls a one-track release towards the run mean, which would
        # otherwise lift a poor single track over the line.
        passing = (
            has_audio
            & (df["audio_percentile"] >= min_pct)
            & (raw_percentile >= min_pct)
        )
        logger.info(
            "Audio floor (>= %sth percentile of your own tracks): %s pass | %s below | "
            "%s without audio",
            min_pct, int(passing.sum()), int((has_audio & ~passing).sum()),
            int((~has_audio).sum()),
        )
        pool = df[passing]
        if len(pool) < ac.top_n_final:
            logger.warning(
                "Only %s releases clear the audio floor (wanted %s) — the list will "
                "be shorter. Lower audio.min_profile_percentile to admit weaker "
                "matches.",
                len(pool), ac.top_n_final,
            )
    else:
        pool = df
        logger.info("Audio similarity computed for %s / %s releases", int(has_audio.sum()), len(df))

    # No bucket quotas here — the best-sounding records win regardless of
    # which bucket they came from. Rank by audio score (stable, so releases
    # without audio keep score's order among themselves at the end), then
    # walk down it applying the have/want caps until top_n_final pass.
    ranked = pool.sort_values(
        "audio_score", ascending=False, kind="stable", na_position="last"
    ).reset_index(drop=True)
    top = select_within_have_want_caps(ranked, config, client)
    if top.empty:
        top = ranked.head(0).copy()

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


def _as_text(value: object) -> str:
    """Render a JSON-list column ('["A", "B"]') or scalar as plain text."""
    if isinstance(value, str) and value.startswith("["):
        try:
            return ", ".join(str(v) for v in json.loads(value))
        except ValueError:
            pass
    return "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)


def _next_review_path(review_dir: Path, today: date | None = None) -> Path:
    """review_<date>.md, or review_<date>_2.md, _3, ... if a list from today exists.

    A second run on the same day (a manual run, an experiment) used to
    overwrite the first day's list.
    """
    stem = f"review_{(today or date.today()):%Y-%m-%d}"
    path, n = review_dir / f"{stem}.md", 2
    while path.exists():
        path, n = review_dir / f"{stem}_{n}.md", n + 1
    return path


def write_review_list(top: pd.DataFrame, path: Path, *, today: date | None = None) -> Path:
    """Write the run's picks as a Markdown listening list.

    Everything on it is new (see score._drop_already_seen) and won't be
    shown again; keepers go on the Discogs wantlist, which also stops the
    pipeline recommending them.
    """
    today = today or date.today()
    lines = [f"# Records to review — {today:%A %d %B %Y}", ""]
    if top.empty:
        lines += ["Nothing cleared the audio floor this week. See the audio_rank log."]
    else:
        lines += [
            f"{len(top)} new records. Like one? Add it to your Discogs wantlist. "
            "Either way, none of these will be shown again.",
            "",
        ]
    for i, row in enumerate(top.to_dict("records"), start=1):
        meta = " · ".join(
            x for x in (
                _as_text(row.get("labels")), release_year(row.get("released")),
                _as_text(row.get("country")),
            ) if x
        )
        match = ""
        if pd.notna(row.get("audio_percentile")):
            tracks = int(row.get("audio_tracks") or 0)
            match = (
                f"Sounds more like your collection than {row['audio_percentile']:.0f}% "
                f"of your own tracks ({tracks} track{'s' if tracks != 1 else ''} heard)"
            )
        links = " · ".join(
            f"[{name}]({url})" for name, url in (
                ("YouTube", row.get("youtube_url")), ("Discogs", row.get("discogs_url"))
            ) if isinstance(url, str) and url
        )
        lines += [
            f"## {i}. {_as_text(row.get('artists'))} – {row.get('title', '')}",
            "",
            meta,
            "",
            f"{_as_text(row.get('styles'))} · via {row.get('bucket', '')}",
            "",
        ]
        if match:
            lines += [match, ""]
        have, want = row.get("have_count"), row.get("want_count")
        if pd.notna(have) and pd.notna(want):
            lines += [f"Wanted by {int(want)}, owned by {int(have)} on Discogs", ""]
        if links:
            lines += [links, ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return path


def run_audio_rank(config: AppConfig, *, force: bool = False, profile_path: Path | None = None) -> Path:
    """Read the shortlist (select's output), run audio ranking, write a versioned top10 CSV."""
    in_path = config.paths.shortlist_file

    if not in_path.is_file():
        raise FileNotFoundError(
            f"Shortlist not found at {in_path}. Run: python main.py select"
        )

    out_path = _next_top10_path(config.paths.exports_dir)

    df = pd.read_csv(in_path)
    logger.info("Loaded a shortlist of %s for audio ranking", len(df))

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
                    "reduce history_exclusion_runs or run the select stage again",
                    len(df),
                )

    top = audio_rank(df, config, profile_path=profile_path)

    export_cols = [
        c for c in [
            "release_id", "bucket", "title", "artists", "labels", "styles",
            "country", "released", "affinity_score", "style_match_count", "preference_match_count",
            "rank_score", "audio_score", "audio_percentile", "audio_sim", "audio_tracks",
            "have_count", "want_count", "want_have_ratio",
            "image_url", "discogs_url", "youtube_url",
        ]
        if c in top.columns
    ]
    top[export_cols].to_csv(out_path, index=False)
    logger.info("Wrote top %s audio-ranked recommendations to %s", len(top), out_path)
    review = write_review_list(top, _next_review_path(config.paths.exports_dir / "review"))
    logger.info("Wrote review list to %s", review)
    return out_path
