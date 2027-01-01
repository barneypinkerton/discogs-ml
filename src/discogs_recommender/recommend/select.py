"""Select the shortlist of candidates that audio_rank will listen to.

(Formerly the "score" stage; it picks under caps and dedup, it computes no score.)

Local-only: no Discogs API calls. Each bucket keeps the ranking signal its own
discovery query produced (affinity_score for affinity, style_match_count for
discovery); have/want counts are fetched later in audio_rank's final selection.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from pathlib import Path
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from discogs_recommender.config import AppConfig
from discogs_recommender.profile.owned import (
    _parse_artist_ids,
    filter_owned_releases,
    load_owned_sets,
    release_master_ids,
    valid_master_id,
)
from discogs_recommender.profile.sync import load_profile
from discogs_recommender.urls import discogs_release_url

logger = logging.getLogger(__name__)


def _parse_list_column(value: object) -> list:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return [value]
    return list(value)


def _normalize_title(title: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(title or "").lower())


def _primary_artist_key(row: pd.Series) -> int | str | None:
    artist_ids = _parse_artist_ids(row.get("artist_ids"))
    if artist_ids:
        return artist_ids[0]
    artists = _parse_list_column(row.get("artists"))
    return artists[0] if artists else None


def _primary_label_key(row: pd.Series) -> int | str | None:
    label_ids = _parse_artist_ids(row.get("label_ids"))
    if label_ids:
        return label_ids[0]
    labels = _parse_list_column(row.get("labels"))
    return labels[0] if labels else None


def _is_various(artists: object) -> bool:
    """True when every credited artist is "Various" (a compilation)."""
    names = {str(a).strip().lower() for a in _parse_list_column(artists)}
    # bool() guard: an empty set is a subset of anything, which would drop
    # every release with no artist data as a "compilation".
    return bool(names) and names <= {"various", "various artists"}


def _work_dedup_key(row: pd.Series) -> tuple[int | str | None, str]:
    return (_primary_artist_key(row), _normalize_title(row.get("title")))


def ensure_master_ids(
    df: pd.DataFrame, conn: sqlite3.Connection | None
) -> pd.DataFrame:
    if "master_id" in df.columns or conn is None or df.empty:
        return df
    lookup = release_master_ids(conn, df["release_id"].astype(int).tolist())
    out = df.copy()
    out["master_id"] = out["release_id"].map(lookup)
    return out


def _build_label_canonical_map(
    conn: sqlite3.Connection,
    label_ids: set[int],
    *,
    batch_size: int = 500,
) -> dict[int, int]:
    """Map each label_id to its root parent for cap-bucketing.

    Prevents the same label family (e.g. Soma Quality Recordings / Soma
    Recordings Ltd.) from filling multiple cap slots.
    """
    if not label_ids:
        return {}
    ids = list(label_ids)
    label_parent: dict[int, int | None] = {}
    for i in range(0, len(ids), batch_size):
        batch = ids[i : i + batch_size]
        p = ",".join("?" * len(batch))
        for lid_raw, parent_raw in conn.execute(
            f"SELECT id, parent_id FROM label WHERE id IN ({p})", batch
        ).fetchall():
            lid = int(lid_raw)
            parent: int | None = None
            if parent_raw is not None:
                s = str(parent_raw).strip()
                if s:
                    try:
                        parent = int(s)
                    except ValueError:
                        pass
            label_parent[lid] = parent

    canonical: dict[int, int] = {}
    for lid in label_ids:
        parent = label_parent.get(lid)
        canonical[lid] = parent if (parent is not None and parent != lid) else lid
    return canonical


def _build_alias_canonical_map(
    conn: sqlite3.Connection,
    artist_ids: set[int],
    *,
    batch_size: int = 500,
) -> dict[int, int]:
    """Map every artist_id to a canonical ID so aliases share one cap bucket.

    Discogs stores aliases by name only (alias_artist_id is always NULL), so we
    resolve name → id via the artist table, then find connected components and
    assign the minimum id in each cluster as the canonical id.
    """
    if not artist_ids:
        return {}

    ids = list(artist_ids)

    # 1. Collect alias names for all primary artists
    alias_rows: list[tuple[int, str]] = []
    for i in range(0, len(ids), batch_size):
        batch = ids[i : i + batch_size]
        p = ",".join("?" * len(batch))
        alias_rows.extend(
            conn.execute(
                f"SELECT artist_id, alias_name FROM artist_alias WHERE artist_id IN ({p})",
                batch,
            ).fetchall()
        )

    if not alias_rows:
        return {aid: aid for aid in artist_ids}

    # 2. Resolve alias names → artist IDs via the artist table
    alias_names = list({name for _, name in alias_rows})
    name_to_ids: dict[str, list[int]] = defaultdict(list)
    for i in range(0, len(alias_names), batch_size):
        batch = alias_names[i : i + batch_size]
        p = ",".join("?" * len(batch))
        for aid, name in conn.execute(
            f"SELECT id, name FROM artist WHERE name IN ({p})", batch
        ).fetchall():
            name_to_ids[name].append(aid)

    # 3. Build undirected adjacency graph
    graph: dict[int, set[int]] = defaultdict(set)
    for artist_id, alias_name in alias_rows:
        for alias_id in name_to_ids.get(alias_name, []):
            if alias_id != artist_id:
                graph[artist_id].add(alias_id)
                graph[alias_id].add(artist_id)

    # 4. BFS to find connected components; canonical = min id in cluster
    canonical: dict[int, int] = {}
    visited: set[int] = set()
    all_ids = set(ids) | {aid for group in name_to_ids.values() for aid in group}

    for start in all_ids:
        if start in visited:
            continue
        component: set[int] = set()
        queue: deque[int] = deque([start])
        while queue:
            node = queue.popleft()
            if node in visited:
                continue
            visited.add(node)
            component.add(node)
            queue.extend(graph[node] - visited)
        canon = min(component)
        for a in component:
            canonical[a] = canon

    # Artists with no aliases map to themselves
    for aid in artist_ids:
        if aid not in canonical:
            canonical[aid] = aid

    return canonical


class _CapTracker:
    """Shared artist/label cap + master/work dedup state for one selection pass.

    alias_map/label_canonical_map collapse Discogs artist aliases and label
    imprints into a single cap bucket so that e.g. Technasia and its aliases
    don't each get their own max_per_artist slots.
    """

    def __init__(
        self,
        config: AppConfig,
        alias_map: dict[int, int] | None,
        label_canonical_map: dict[int, int] | None,
    ) -> None:
        self.sc = config.select
        self.alias_map = alias_map or {}
        self.label_canonical_map = label_canonical_map or {}
        self.artist_counts: dict[int | str, int] = {}
        self.label_counts: dict[int | str, int] = {}
        self.seen_masters: set[int] = set()
        self.seen_works: set[tuple[int | str | None, str]] = set()

    def try_accept(self, row: pd.Series) -> bool:
        artist = _primary_artist_key(row)
        canonical_artist = (
            self.alias_map.get(artist, artist) if isinstance(artist, int) else artist
        )
        if (
            canonical_artist is not None
            and self.artist_counts.get(canonical_artist, 0) >= self.sc.max_per_artist
        ):
            return False

        label = _primary_label_key(row)
        canonical_label = (
            self.label_canonical_map.get(label, label) if isinstance(label, int) else label
        )
        if (
            canonical_label is not None
            and self.label_counts.get(canonical_label, 0) >= self.sc.max_per_label
        ):
            return False

        master = valid_master_id(row.get("master_id"))
        if master is not None:
            if master in self.seen_masters:
                return False
            self.seen_masters.add(master)
        else:
            work_key = _work_dedup_key(row)
            if work_key in self.seen_works:
                return False
            self.seen_works.add(work_key)

        if canonical_artist is not None:
            self.artist_counts[canonical_artist] = self.artist_counts.get(canonical_artist, 0) + 1
        if canonical_label is not None:
            self.label_counts[canonical_label] = self.label_counts.get(canonical_label, 0) + 1
        return True


# Selection order: highest-confidence bucket picks first, so when an artist
# appears in more than one bucket the collection-derived pick claims the cap
# slot. (Bucket *attribution* is the opposite — discover.py assigns a release
# that qualifies for several buckets to the narrowest one.) Shortfall backfill
# follows this order too.
BUCKET_ORDER = ("affinity", "discovery", "preference")


def _bucket_targets(
    config: AppConfig, present: list[str], total: int
) -> dict[str, int]:
    """Split *total* slots across the buckets actually present.

    When the wizard supplied preferences, all three buckets share the pool
    evenly so explicit picks carry the same weight as the collection-derived
    ones. Otherwise discovery takes its configured fraction and affinity keeps
    the rest. Either way affinity absorbs the rounding remainder, so the
    targets always sum to *total*.
    """
    if "preference" in present:
        base, extra = divmod(total, len(present))
        targets = {b: base for b in present}
        targets["affinity" if "affinity" in present else present[-1]] += extra
        return targets

    targets: dict[str, int] = {}
    remaining = total
    if "discovery" in present:
        targets["discovery"] = round(total * config.discover.discovery_pool_fraction)
        remaining -= targets["discovery"]
    if "affinity" in present:
        targets["affinity"] = max(0, remaining)
    return targets


def preference_tier_quotas(
    available: dict[int, int], total: int, full_share: float
) -> dict[int, int]:
    """Split *total* preference slots across match-count tiers.

    *available* maps tier (how many wizard criteria a release matches) to how
    many releases sit in it. The top tier present gets *full_share* of the
    slots and the lower tiers split the rest evenly, so partial matches get
    through even when full matches alone could fill every slot. A tier with
    fewer releases than its quota passes the leftover on, highest tier first,
    so the total is still met when the pool allows. full_share=1.0 reproduces
    strict match-count order.
    """
    tiers = sorted((t for t, n in available.items() if n > 0), reverse=True)
    if not tiers or total <= 0:
        return {}
    full_share = min(max(full_share, 0.0), 1.0)
    top, lower = tiers[0], tiers[1:]

    quotas = {top: total}
    if lower:
        quotas[top] = min(total, int(total * full_share + 0.5))
        base, extra = divmod(total - quotas[top], len(lower))
        for i, tier in enumerate(lower):
            quotas[tier] = base + (1 if i < extra else 0)

    quotas = {t: min(q, available[t]) for t, q in quotas.items()}
    slack = total - sum(quotas.values())
    for tier in tiers:
        if slack <= 0:
            break
        add = min(slack, available[tier] - quotas[tier])
        quotas[tier] += add
        slack -= add
    return quotas


def select_shortlist(
    df: pd.DataFrame,
    config: AppConfig,
    conn: sqlite3.Connection | None = None,
    alias_map: dict[int, int] | None = None,
    label_canonical_map: dict[int, int] | None = None,
) -> pd.DataFrame:
    """Select up to top_n_export rows with artist/label caps and no duplicate works.

    When *df* has a "discovery" bucket alongside "affinity", the target count
    is split proportionally (config.discover.discovery_pool_fraction) with
    cap/dedup state shared across both pools, and either bucket may backfill
    from the other if it comes up short of its quota — so a hard-hit owned
    artist/label filter on one bucket doesn't quietly shrink the final count.
    Otherwise the whole frame is treated as a single pool.
    """
    if df.empty:
        return df

    ranked = ensure_master_ids(df, conn)
    tracker = _CapTracker(config, alias_map, label_canonical_map)

    def _pick(source: pd.DataFrame, n: int) -> list[pd.Series]:
        picks: list[pd.Series] = []
        for _, row in source.iterrows():
            if len(picks) >= n:
                break
            if tracker.try_accept(row):
                picks.append(row)
        return picks

    target = config.select.top_n_export
    if "bucket" not in ranked.columns:
        return pd.DataFrame(_pick(ranked, target)).reset_index(drop=True)

    bucket_col = ranked["bucket"].fillna("affinity")
    present = [b for b in BUCKET_ORDER if (bucket_col == b).any()]
    if len(present) <= 1:
        return pd.DataFrame(_pick(ranked, target)).reset_index(drop=True)

    targets = _bucket_targets(config, present, target)
    logger.info(
        "Bucketed selection targets — %s",
        " | ".join(f"{b}: {targets.get(b, 0)}" for b in present),
    )

    def _pick_preference(pool: pd.DataFrame, n: int) -> list[pd.Series]:
        """Fill the preference quota tier by tier (see preference_tier_quotas).

        Picking straight down the pool would give every slot to full matches,
        since the pool is sorted by match count.
        """
        if "preference_match_count" not in pool.columns:
            return _pick(pool, n)
        tier = pool["preference_match_count"].fillna(0).astype(int)
        quotas = preference_tier_quotas(
            tier.value_counts().to_dict(), n, config.discover.preference_full_match_share
        )
        chosen: list[pd.Series] = []
        for t in sorted(quotas, reverse=True):
            chosen += _pick(pool[tier == t], quotas[t])
        # Caps/dedup can leave a tier short; top up from the whole pool.
        # Already-chosen rows are rejected by the tracker's dedup state.
        if len(chosen) < n:
            chosen += _pick(pool, n - len(chosen))
        return chosen

    pools = {b: ranked[bucket_col == b] for b in present}
    picks = {
        b: (_pick_preference if b == "preference" else _pick)(pools[b], targets.get(b, 0))
        for b in present
    }

    # If a bucket came up short of its quota (e.g. the owned-artist filter guts
    # the affinity pool, since it's built from artists you already know), let
    # the other pools fill the gap rather than quietly returning fewer than
    # top_n_export. tracker's shared cap/dedup state means a further call on the
    # same pool only returns genuinely new rows (already-picked ones get
    # skipped by try_accept).
    shortfall = target - sum(len(p) for p in picks.values())
    for bucket in present:
        if shortfall <= 0:
            break
        extra = _pick(pools[bucket], shortfall)
        picks[bucket] = picks[bucket] + extra
        shortfall -= len(extra)

    combined = pd.DataFrame([row for b in present for row in picks[b]])
    logger.info(
        "Bucketed picks — %s | total: %s",
        " | ".join(f"{b}: {len(picks[b])}" for b in present),
        len(combined),
    )
    # Each bucket keeps its own ranking signal (affinity_score /
    # style_match_count / preference_match_count) rather than being forced onto
    # one blended scale, so rows stay grouped by bucket in that order.
    return combined.reset_index(drop=True)




def _previously_shown(exports_dir: Path) -> pd.DataFrame:
    """release_id, artists, title of every release in an earlier final list."""
    frames = []
    for path in (exports_dir / "top10").glob("top10_v*.csv"):
        try:
            t = pd.read_csv(path)
        except (ValueError, OSError) as exc:
            logger.debug("Could not read %s: %s", path, exc)
            continue
        for col in ("artists", "title"):
            if col not in t.columns:
                t[col] = ""
        frames.append(t[["release_id", "artists", "title"]])
    if not frames:
        return pd.DataFrame(columns=["release_id", "artists", "title"])
    return pd.concat(frames, ignore_index=True)


def _name_work_key(artists: object, title: object) -> str | None:
    """First credited artist + title, normalised: the same record across
    pressings when there's no master to go by. None when either is missing,
    so blank names never match each other."""
    names = _parse_list_column(artists)
    artist = _normalize_title(names[0] if names else "")
    name = _normalize_title(title if isinstance(title, str) else "")
    return f"{artist}|{name}" if artist and name else None


def _previously_shown_ids(exports_dir: Path) -> set[int]:
    """Release ids from every earlier final list (exports/top10/top10_v*.csv)."""
    return set(_previously_shown(exports_dir)["release_id"].astype(int))


def _drop_already_seen(
    df: pd.DataFrame, config: AppConfig, conn: sqlite3.Connection | None = None
) -> pd.DataFrame:
    """Keep each run to genuinely new records.

    Previously shown: anything in an earlier final list never comes back, so
    a weekly review list is all new — liked records go on the wantlist (and
    drop out as owned), unwanted ones simply never return. That includes
    other pressings of the same record: matched on Discogs master (looked
    up via *conn*), or first artist + title where there's no master. A
    repress of an already-shown 12" reappeared three weeks later before this.
    Already audio-scored: those were heard and ranked in an earlier run, so
    re-picking them spends download/embedding time re-judging the same
    releases instead of exploring new ones.
    """
    sc = config.select
    seen: dict[str, set[int]] = {}
    if sc.exclude_previously_shown:
        seen["previously shown"] = _previously_shown_ids(config.paths.exports_dir)
    if sc.skip_audio_scored:
        from discogs_recommender.audio.embed import load_embedding_cache

        # Screened-only releases count too: they were heard (on excerpts)
        # and lost out, so re-picking them would just re-download them.
        seen["already audio-scored"] = set(
            load_embedding_cache(config.paths.candidate_embeddings_cache)
        ) | set(load_embedding_cache(config.paths.screen_cache_path()))
    for reason, ids in seen.items():
        before = len(df)
        df = df[~df["release_id"].astype(int).isin(ids)].reset_index(drop=True)
        logger.info("Dropped %s %s candidates (%s → %s)", before - len(df), reason, before, len(df))

    if sc.exclude_previously_shown and not df.empty:
        shown = _previously_shown(config.paths.exports_dir)
        if not shown.empty:
            shown_masters: set[int] = set()
            if conn is not None:
                lookup = release_master_ids(conn, shown["release_id"].astype(int).tolist())
                shown_masters = {m for m in lookup.values() if m is not None}
            shown_works = {_name_work_key(a, t) for a, t in zip(shown["artists"], shown["title"])} - {None}
            masters = df["master_id"].map(valid_master_id) if "master_id" in df.columns else pd.Series(None, index=df.index)
            blank = pd.Series("", index=df.index)
            works = [
                _name_work_key(a, t)
                for a, t in zip(df["artists"] if "artists" in df else blank, df["title"] if "title" in df else blank)
            ]
            repeat = masters.isin(shown_masters) | pd.Series(works, index=df.index).isin(shown_works)
            if repeat.any():
                logger.info(
                    "Dropped %s other pressings of previously shown records (%s → %s)",
                    int(repeat.sum()), len(df), len(df) - int(repeat.sum()),
                )
                df = df[~repeat].reset_index(drop=True)
    return df


def select_candidates(config: AppConfig, *, force: bool = False) -> Path:
    """Read candidates CSV, filter, select, write the shortlist.

    Purely local: no Discogs API calls. Each bucket keeps the ranking signal
    its own query produced (affinity_score / style_match_count); have/want
    counts are fetched later, during audio_rank's final selection, where only
    a handful of releases actually need them.
    """
    in_path = config.paths.candidates_file
    out_path = config.paths.shortlist_file
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not in_path.is_file():
        raise FileNotFoundError(
            f"Candidates not found at {in_path}. Run: python main.py discover"
        )

    if out_path.is_file() and not force:
        logger.info(
            "Shortlist exists at %s (use --force to rebuild)", out_path
        )
        return out_path

    df = pd.read_csv(in_path)
    logger.info("Loaded %s candidates", len(df))

    if "affinity_score" not in df.columns:
        raise ValueError(
            f"{in_path} predates the affinity_score/style_match_count columns. "
            "Re-run: python main.py discover --force"
        )

    if "artists" in df.columns:
        # Safety net against stale candidates.csv caches predating the SQL-level
        # compilation exclusion in discover.py — discover_candidates() reuses
        # its cache on file existence alone, so this guards against Various
        # Artists compilations silently leaking back into recommendations.
        before_va = len(df)
        df = df[~df["artists"].apply(_is_various)].reset_index(drop=True)
        if len(df) != before_va:
            logger.info("Compilation safety filter: %s → %s candidates", before_va, len(df))

    conn = sqlite3.connect(config.paths.db_path)
    try:
        profile_path = config.paths.profile_releases
        profile: list[dict] = []
        if profile_path.is_file():
            profile, profile_truncated = load_profile(profile_path)
            if profile_truncated:
                logger.warning(
                    "Profile at %s is marked incomplete (a prior sync hit a broken "
                    "Discogs resource) — scoring will use a partial collection/"
                    "wantlist. Re-run sync_profile to refresh.",
                    profile_path,
                )
            owned_releases, owned_masters = load_owned_sets(profile, conn)
            before_owned = len(df)
            df = filter_owned_releases(df, owned_releases, owned_masters, conn=conn)
            if before_owned != len(df):
                logger.info(
                    "Excluded %s already-owned candidates (%s → %s)",
                    before_owned - len(df),
                    before_owned,
                    len(df),
                )
        else:
            logger.warning(
                "Profile missing at %s; cannot exclude owned releases", profile_path
            )

        # Exclude releases crediting an artist already in the collection or
        # wantlist. Labels are deliberately NOT excluded: owning a label is the
        # signal that you want *more* from it, so a release on a label you own
        # by an artist you don't own is exactly what the affinity bucket is for.
        # discover already applies this in SQL; this repeat is a safety net
        # for a candidates.csv cached before that change (or a profile synced
        # since), and normally removes nothing.
        if config.select.exclude_owned_artists and profile:
            owned_artist_ids: set[int] = {
                int(aid)
                for row in profile
                for aid in (row.get("artist_ids") or [])
            }

            def _is_novel(row: pd.Series) -> bool:
                return not any(
                    int(aid) in owned_artist_ids
                    for aid in _parse_artist_ids(row["artist_ids"])
                )

            before_artist = len(df)
            df = df[df.apply(_is_novel, axis=1)].reset_index(drop=True)
            logger.info(
                "Owned artist filter: %s → %s candidates", before_artist, len(df)
            )

        df = _drop_already_seen(df, config, conn)

        primary_artist_ids = {
            int(ids[0])
            for val in df["artist_ids"]
            for ids in [_parse_artist_ids(val)]
            if ids
        }
        alias_map = _build_alias_canonical_map(conn, primary_artist_ids)
        logger.info(
            "Alias map built: %s artists → %s canonical groups",
            len(primary_artist_ids),
            len(set(alias_map.values())),
        )
        primary_label_ids = {
            int(ids[0])
            for val in df["label_ids"]
            for ids in [_parse_artist_ids(val)]
            if ids
        }
        label_canonical_map = _build_label_canonical_map(conn, primary_label_ids)
        logger.info(
            "Label map built: %s labels → %s canonical groups",
            len(primary_label_ids),
            len(set(label_canonical_map.values())),
        )
        top = select_shortlist(
            df, config, conn, alias_map=alias_map, label_canonical_map=label_canonical_map
        )
        logger.info("Selected a shortlist of %s", len(top))
    finally:
        conn.close()

    if "release_id" in top.columns:
        top["discogs_url"] = top["release_id"].map(discogs_release_url)

    export_cols = [
        c
        for c in [
            "release_id",
            "bucket",
            "title",
            "artists",
            "labels",
            "styles",
            "country",
            "released",
            "affinity_score",
            "style_match_count",
            "style_match_share",
            "preference_match_count",
            "master_id",
            "discogs_url",
        ]
        if c in top.columns
    ]
    top[export_cols].to_csv(out_path, index=False)
    logger.info("Wrote shortlist of %s to %s", len(top), out_path)
    return out_path
