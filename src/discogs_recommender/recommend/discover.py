"""Discover candidate releases via SQLite (v12 SQL expansion)."""

from __future__ import annotations

import json
import logging
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from discogs_recommender.config import AppConfig
from discogs_recommender.profile.owned import (
    filter_owned_releases,
    load_owned_sets,
    owned_release_ids,
)
from discogs_recommender.profile.sync import load_profile
from discogs_recommender.recommend.select import preference_tier_quotas
from discogs_recommender.ui.preferences import UserPreferences

logger = logging.getLogger(__name__)


def _safe_int(value: object) -> int | None:
    """Parse DB/API ids; Discogs SQLite dumps may use empty strings for nulls."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _load_profile(config: AppConfig) -> list[dict[str, Any]]:
    path = config.paths.profile_releases
    if not path.is_file():
        raise FileNotFoundError(
            f"Profile not found at {path}. Run: python main.py sync_profile"
        )
    releases, truncated = load_profile(path)
    if truncated:
        logger.warning(
            "Profile at %s is marked incomplete (a prior sync hit a broken "
            "Discogs resource) — discovery will be built from a partial "
            "collection/wantlist. Re-run sync_profile to refresh.",
            path,
        )
    return releases


def _build_base_scores(
    profile: list[dict[str, Any]], config: AppConfig
) -> tuple[dict[int, float], dict[int, float], set[int]]:
    artist_scores: dict[int, float] = defaultdict(float)
    label_scores: dict[int, float] = defaultdict(float)
    owned = owned_release_ids(profile)

    for row in profile:
        weight = (
            config.profile.collection_weight
            if row["source"] == "collection"
            else config.profile.wantlist_weight
        )
        for aid in row.get("artist_ids") or []:
            artist_scores[int(aid)] += weight
        for lid in row.get("label_ids") or []:
            label_scores[int(lid)] += weight

    return dict(artist_scores), dict(label_scores), owned


def _expand_label_families(
    conn: sqlite3.Connection,
    label_scores: dict[int, float],
    config: AppConfig,
) -> None:
    dc = config.discover
    seed_ids = list(label_scores.keys())
    if not seed_ids:
        return

    placeholders = ",".join("?" * len(seed_ids))

    sublabels = pd.read_sql(
        f"""
        SELECT id, parent_id FROM label
        WHERE parent_id IN ({placeholders})
        """,
        conn,
        params=seed_ids,
    )
    for _, row in sublabels.iterrows():
        lid = _safe_int(row["id"])
        parent_id = _safe_int(row["parent_id"])
        if lid is None or parent_id is None:
            continue
        parent_score = label_scores.get(parent_id, 0)
        label_scores[lid] = label_scores.get(lid, 0) + parent_score * dc.family_decay

    parents = pd.read_sql(
        f"""
        SELECT id, parent_id FROM label
        WHERE id IN ({placeholders})
          AND parent_id IS NOT NULL AND CAST(parent_id AS TEXT) != ''
        """,
        conn,
        params=seed_ids,
    )
    new_parent_ids: set[int] = set()
    for _, row in parents.iterrows():
        pid = _safe_int(row["parent_id"])
        lid = _safe_int(row["id"])
        if pid is None or lid is None:
            continue
        child_score = label_scores.get(lid, 0)
        label_scores[pid] = label_scores.get(pid, 0) + child_score * dc.family_decay
        new_parent_ids.add(pid)

    if new_parent_ids:
        pp = ",".join("?" * len(new_parent_ids))
        siblings = pd.read_sql(
            f"SELECT id, parent_id FROM label WHERE parent_id IN ({pp})",
            conn,
            params=list(new_parent_ids),
        )
        for _, row in siblings.iterrows():
            lid = _safe_int(row["id"])
            parent_id = _safe_int(row["parent_id"])
            if lid is None or parent_id is None:
                continue
            if lid not in label_scores:
                parent_score = label_scores.get(parent_id, 0)
                label_scores[lid] = parent_score * dc.family_decay * dc.sibling_decay_factor

    logger.info("Labels after family expansion: %s", len(label_scores))


def _expand_cross_affinity(
    conn: sqlite3.Connection,
    artist_scores: dict[int, float],
    label_scores: dict[int, float],
    config: AppConfig,
) -> None:
    dc = config.discover
    genre = dc.genre

    top_artists = [
        aid
        for aid, _ in sorted(artist_scores.items(), key=lambda x: x[1], reverse=True)[
            : dc.top_artists_for_expansion
        ]
    ]
    if top_artists:
        ap = ",".join("?" * len(top_artists))
        artist_labels = pd.read_sql(
            f"""
            SELECT DISTINCT rl.label_id
            FROM release_label rl
            JOIN release_artist ra ON rl.release_id = ra.release_id
            JOIN release_genre rg ON rl.release_id = rg.release_id
            WHERE ra.artist_id IN ({ap}) AND ra.extra = 0 AND rg.genre = ?
            """,
            conn,
            params=[*top_artists, genre],
        )
        for _, row in artist_labels.iterrows():
            lid = _safe_int(row["label_id"])
            if lid is not None and lid not in label_scores:
                label_scores[lid] = dc.artist_to_label_decay

    top_labels = [
        lid
        for lid, _ in sorted(label_scores.items(), key=lambda x: x[1], reverse=True)[
            : dc.top_labels_for_expansion
        ]
    ]
    if top_labels:
        lp = ",".join("?" * len(top_labels))
        label_artists = pd.read_sql(
            f"""
            SELECT DISTINCT ra.artist_id
            FROM release_artist ra
            JOIN release_label rl ON ra.release_id = rl.release_id
            JOIN release_genre rg ON ra.release_id = rg.release_id
            WHERE rl.label_id IN ({lp}) AND ra.extra = 0 AND rg.genre = ?
            """,
            conn,
            params=[*top_labels, genre],
        )
        for _, row in label_artists.iterrows():
            aid = _safe_int(row["artist_id"])
            if aid is not None and aid not in artist_scores:
                artist_scores[aid] = dc.label_to_artist_decay

    logger.info(
        "After cross-expansion — artists: %s | labels: %s",
        len(artist_scores),
        len(label_scores),
    )


def _load_temp_tables(
    conn: sqlite3.Connection,
    artist_scores: dict[int, float],
    label_scores: dict[int, float],
    owned_releases: set[int],
    owned_masters: set[int],
    owned_artists: set[int],
) -> None:
    """Write affinity scores and owned sets into SQLite temp tables."""
    for tbl in (
        "tmp_artist_affinity",
        "tmp_label_affinity",
        "tmp_owned_release",
        "tmp_owned_master",
        "tmp_owned_artist",
    ):
        conn.execute(f"DROP TABLE IF EXISTS {tbl}")

    conn.execute(
        "CREATE TEMP TABLE tmp_artist_affinity (artist_id INTEGER PRIMARY KEY, score REAL)"
    )
    conn.execute(
        "CREATE TEMP TABLE tmp_label_affinity (label_id INTEGER PRIMARY KEY, score REAL)"
    )
    conn.execute("CREATE TEMP TABLE tmp_owned_release (release_id INTEGER PRIMARY KEY)")
    conn.execute("CREATE TEMP TABLE tmp_owned_master (master_id INTEGER PRIMARY KEY)")
    conn.execute("CREATE TEMP TABLE tmp_owned_artist (artist_id INTEGER PRIMARY KEY)")

    conn.executemany("INSERT INTO tmp_artist_affinity VALUES (?, ?)", artist_scores.items())
    conn.executemany("INSERT INTO tmp_label_affinity VALUES (?, ?)", label_scores.items())
    conn.executemany(
        "INSERT INTO tmp_owned_release VALUES (?)", ((r,) for r in owned_releases)
    )
    conn.executemany(
        "INSERT INTO tmp_owned_master VALUES (?)", ((m,) for m in owned_masters)
    )
    conn.executemany(
        "INSERT INTO tmp_owned_artist VALUES (?)", ((a,) for a in owned_artists)
    )
    conn.commit()
    logger.info(
        "Temp tables loaded — artists: %s | labels: %s | owned releases: %s | "
        "owned masters: %s | owned artists: %s",
        len(artist_scores),
        len(label_scores),
        len(owned_releases),
        len(owned_masters),
        len(owned_artists),
    )


def _profile_styles(
    conn: sqlite3.Connection,
    profile: list[dict[str, Any]],
    config: AppConfig,
) -> list[str]:
    """Return the distinct styles appearing anywhere in the collection/wantlist.

    No weighting/IDF — just the set of styles you actually have, used as the
    discovery bucket's match list when the wizard didn't supply explicit
    preferred styles.
    """
    release_ids = [int(row["release_id"]) for row in profile]
    styles: set[str] = set()
    batch_size = config.discover.sql_batch_size

    for i in range(0, len(release_ids), batch_size):
        batch = release_ids[i : i + batch_size]
        p = ",".join("?" * len(batch))
        for (style,) in conn.execute(
            f"SELECT DISTINCT style FROM release_style WHERE release_id IN ({p})", batch
        ).fetchall():
            if style:
                styles.add(str(style).strip())

    if not styles:
        logger.warning("No styles found in profile — discovery bucket will be empty")
    return sorted(styles)


# Compilations are excluded entirely at the source — there's no separate
# compilation bucket, so every query needs this, baked into one constant.
_OWNED_EXCLUSION = """AND r.id NOT IN (SELECT release_id FROM tmp_owned_release)
      AND (
          r.master_id IS NULL
          OR r.master_id = 0
          OR r.master_id NOT IN (SELECT master_id FROM tmp_owned_master)
      )
      AND r.id NOT IN (SELECT release_id FROM release_artist
          WHERE LOWER(TRIM(artist_name)) = 'various')"""

# Releases crediting an artist already in the collection/wantlist. Applied in
# SQL (not just in score) so these rows never take up pool slots: the
# affinity bucket ranks by artist affinity, and the artists with the highest
# affinity are exactly the ones you already own, so filtering them after the
# LIMIT left most of that bucket's quota as rows score would throw away.
# Owned artists keep their affinity scores; those still drive the
# artist→label expansion.
_OWNED_ARTIST_EXCLUSION = """
      AND r.id NOT IN (
          SELECT ra_o.release_id FROM release_artist ra_o
          JOIN tmp_owned_artist oa ON ra_o.artist_id = oa.artist_id
          WHERE ra_o.extra = 0
      )"""


def _exclusions(config: AppConfig) -> str:
    """SQL exclusion clauses shared by every bucket query."""
    if config.select.exclude_owned_artists:
        return _OWNED_EXCLUSION + _OWNED_ARTIST_EXCLUSION
    return _OWNED_EXCLUSION


# Records only: 12" vinyl and LPs. Besides matching what you actually buy, this
# is what keeps DJ mixes and compilations out — they're near-universally CD or
# digital, so no title-pattern matching is needed to catch them.
_VINYL_FILTER = """AND EXISTS (
          SELECT 1 FROM release_format rf
          WHERE rf.release_id = r.id
            AND rf.name = 'Vinyl'
            AND (rf.descriptions LIKE '%12"%' OR rf.descriptions LIKE '%LP%')
      )"""


# Tiebreak for every bucket: a fixed pseudo-random shuffle of release ids
# (Knuth multiplicative hash, stays well inside SQLite's 64-bit integers).
#
# Each bucket's ranking signal is coarse — a handful of distinct style-match
# counts or preference tiers, and heavily repeated affinity sums — so the
# tiebreak decides most of the order. It used to be `released DESC`, which
# made each bucket "the newest records that qualify": a 1995–2008 preference
# range came back as 33 picks from 2008, and discovery as all 2023–24. A
# shuffle spreads picks across years in proportion to how many releases each
# year has, and being fixed keeps runs reproducible and comparable.
_SHUFFLE_KEY = "(({col} * 2654435761) % 4294967296)"


def _shuffle(col: str = "r.id") -> str:
    return _SHUFFLE_KEY.format(col=col)


_CANDIDATE_SQL = """
    SELECT
        r.id      AS release_id,
        r.title,
        r.country,
        r.released,
        r.master_id,
        COALESCE(aa.max_score, 0.0) + COALESCE(la.max_score, 0.0) AS affinity_score,
        0         AS style_match_count
    FROM release r
    JOIN release_genre rg ON r.id = rg.release_id
    LEFT JOIN (
        SELECT ra.release_id, MAX(af.score) AS max_score
        FROM release_artist ra
        JOIN tmp_artist_affinity af ON ra.artist_id = af.artist_id
        WHERE ra.extra = 0
        GROUP BY ra.release_id
    ) aa ON r.id = aa.release_id
    LEFT JOIN (
        SELECT rl.release_id, MAX(lf.score) AS max_score
        FROM release_label rl
        JOIN tmp_label_affinity lf ON rl.label_id = lf.label_id
        GROUP BY rl.release_id
    ) la ON r.id = la.release_id
    WHERE rg.genre = ?
      -- Only releases with a real artist or label link. Without this, once
      -- the linked releases run out the LIMIT fills with arbitrary
      -- zero-score releases labelled "affinity".
      AND (aa.max_score IS NOT NULL OR la.max_score IS NOT NULL)
      {owned_exclusion}
      {vinyl_filter}
    ORDER BY affinity_score DESC, {shuffle_key}
    LIMIT ?
"""

# Single template for the discovery bucket, regardless of whether its style
# list came from the wizard (preferred_styles) or was learned from the
# collection/wantlist (see _profile_styles) — both are just "match against
# this list of styles," so there's only one query to maintain.
#
# max_release_styles caps a release's TOTAL style tags. Without it, ranking by
# COUNT(*) of matched styles just selects for tag spam: a DJ mix tagged with 50
# styles matches ~19 of yours by sheer volume and outranks a focused 2-style
# 12". Real records are narrowly tagged (the affinity bucket averages 2 styles),
# so this cap is what keeps the discovery bucket made of records rather than
# mixes and self-released dumps.
_STYLE_MATCH_SQL = """
    SELECT
        r.id      AS release_id,
        r.title,
        r.country,
        r.released,
        r.master_id,
        0.0       AS affinity_score,
        COUNT(DISTINCT rs.style) AS style_match_count,
        COUNT(DISTINCT rs.style) * 1.0 / tot.n AS style_match_share
    FROM release r
    JOIN release_genre rg ON r.id = rg.release_id
    JOIN release_style rs ON r.id = rs.release_id
    JOIN (
        SELECT release_id, COUNT(DISTINCT style) AS n
        FROM release_style GROUP BY release_id
    ) tot ON tot.release_id = r.id
    WHERE rg.genre = ?
      AND rs.style IN ({style_placeholders})
      AND tot.n <= {max_release_styles}
      {owned_exclusion}
      {vinyl_filter}
    GROUP BY r.id
    HAVING COUNT(DISTINCT rs.style) >= {min_style_matches}
    -- Rank by the SHARE of a release's styles that are yours, not the count.
    -- Ranking by count meant "most tags wins": every discovery pick matched
    -- 5 styles (the cap), and 5-style releases are genre-mixed records that
    -- sounded least like the collection (median 10th percentile on audio vs
    -- 25th for 2-style releases). By share, a 2-style release whose tags are
    -- both yours ranks level with a 5-for-5 one; most tie at 1.0, so the
    -- shuffle (see _SHUFFLE_KEY) decides among them.
    ORDER BY style_match_share DESC, {shuffle_key}
    LIMIT ?
"""


# The preference bucket exists to surface things your collection does NOT
# already point at — explicit wizard picks for styles/countries/eras you don't
# own. It sits alongside affinity/discovery with its own quota rather than
# overriding them, so wizard picks add representation instead of becoming the
# whole run.
#
# Releases are grouped into tiers by how many criteria they match. A single
# ORDER BY match count + LIMIT would hand every row to full matches (there
# are always more of those than the limit), so this returns up to `limit`
# rows of *each* tier (shuffled, see _SHUFFLE_KEY) and
# _query_preference_bucket splits the quota across tiers in Python.
_PREFERENCE_SQL = """
    WITH matched AS (
        SELECT
            r.id      AS release_id,
            r.title,
            r.country,
            r.released,
            r.master_id,
            0.0       AS affinity_score,
            0         AS style_match_count,
            ({criteria_sum}) AS preference_match_count,
            {shuffle_key} AS shuffle_key
        FROM release r
        JOIN release_genre rg ON r.id = rg.release_id
        WHERE rg.genre = ?
          AND ({criteria_any})
          AND (
              SELECT COUNT(DISTINCT rs_all.style) FROM release_style rs_all
              WHERE rs_all.release_id = r.id
          ) <= {max_release_styles}
          {owned_exclusion}
          {vinyl_filter}
    ),
    ranked AS (
        SELECT *, ROW_NUMBER() OVER (
            PARTITION BY preference_match_count ORDER BY shuffle_key
        ) AS tier_rank
        FROM matched
    )
    SELECT release_id, title, country, released, master_id,
           affinity_score, style_match_count, preference_match_count
    FROM ranked
    WHERE tier_rank <= ?
    ORDER BY preference_match_count DESC, shuffle_key
"""


def _preference_criteria(
    user_prefs: UserPreferences | None,
) -> tuple[list[str], list[Any]]:
    """Build one SQL condition per wizard criterion, with its bind params.

    Returns ``(conditions, params)``. Each condition is a standalone boolean
    expression; the caller ORs them for matching and sums them (as 0/1) for
    ranking, so the params are bound twice in that order.
    """
    if user_prefs is None:
        return [], []

    conditions: list[str] = []
    params: list[Any] = []

    if user_prefs.preferred_styles:
        placeholders = ",".join("?" * len(user_prefs.preferred_styles))
        conditions.append(
            "EXISTS (SELECT 1 FROM release_style rs_p "
            f"WHERE rs_p.release_id = r.id AND rs_p.style IN ({placeholders}))"
        )
        params.extend(user_prefs.preferred_styles)

    if user_prefs.preferred_countries:
        placeholders = ",".join("?" * len(user_prefs.preferred_countries))
        conditions.append(f"r.country IN ({placeholders})")
        params.extend(user_prefs.preferred_countries)

    if user_prefs.year_from is not None and user_prefs.year_to is not None:
        conditions.append(
            "CAST(SUBSTR(r.released, 1, 4) AS INTEGER) BETWEEN ? AND ?"
        )
        params.extend([user_prefs.year_from, user_prefs.year_to])

    return conditions, params


def _query_preference_bucket(
    conn: sqlite3.Connection,
    config: AppConfig,
    user_prefs: UserPreferences | None,
    limit: int,
) -> pd.DataFrame:
    """Releases matching any wizard criterion, with *limit* split across
    match-count tiers (see score.preference_tier_quotas) so partial matches
    are represented, not just full ones.
    """
    conditions, params = _preference_criteria(user_prefs)
    if not conditions or limit <= 0:
        return pd.DataFrame()

    dc = config.discover
    criteria_sum = " + ".join(f"(CASE WHEN {c} THEN 1 ELSE 0 END)" for c in conditions)
    criteria_any = " OR ".join(conditions)

    sql = _PREFERENCE_SQL.format(
        criteria_sum=criteria_sum,
        criteria_any=criteria_any,
        owned_exclusion=_exclusions(config),
        shuffle_key=_shuffle(),
        max_release_styles=dc.max_release_styles,
        vinyl_filter=_VINYL_FILTER if dc.vinyl_only else "",
    )
    # Bind order follows the SQL text: the sum in SELECT, then genre, then the
    # same criteria again in WHERE, then the per-tier row limit.
    df = pd.read_sql(sql, conn, params=[*params, dc.genre, *params, limit])
    if df.empty:
        return df

    quotas = preference_tier_quotas(
        df["preference_match_count"].value_counts().to_dict(),
        limit,
        dc.preference_full_match_share,
    )
    # Rows arrive sorted by tier, then by the shuffle key, so head() per tier
    # takes a year-spread sample of each rather than its newest releases.
    kept = [
        df[df["preference_match_count"] == tier].head(quota)
        for tier, quota in sorted(quotas.items(), reverse=True)
    ]
    out = pd.concat(kept, ignore_index=True)
    logger.info(
        "Preference tiers (criteria matched: rows) — %s",
        " | ".join(f"{t}: {q}" for t, q in sorted(quotas.items(), reverse=True)),
    )
    return out


def _query_all_electronic(
    conn: sqlite3.Connection,
    config: AppConfig,
    style_list: list[str],
    min_style_matches: int,
    user_prefs: UserPreferences | None = None,
) -> pd.DataFrame:
    """Build the candidate pool from up to three buckets:

    - Affinity: releases ranked by label/artist affinity score built from your
      collection/wantlist.
    - Discovery: releases matching *style_list* — the styles learned from your
      collection/wantlist (see _profile_styles) — with no relationship to
      owned artists/labels required.
    - Preference: only when the wizard supplied explicit styles/countries/
      years. These are deliberately things your collection does *not* already
      point at, so this bucket adds representation for them rather than
      replacing the other two.

    With preferences the three split the pool evenly; without them discovery
    takes config.discover.discovery_pool_fraction and affinity the remainder.

    Compilations are excluded at the SQL level for every bucket (see
    _OWNED_EXCLUSION) — there is no separate compilation bucket.
    """
    dc = config.discover
    total = dc.candidate_pool_limit

    # Mirror the selection split (see score._bucket_targets): an even
    # three-way share when the wizard gave preferences, otherwise discovery's
    # configured fraction with affinity taking the rest.
    has_prefs = bool(_preference_criteria(user_prefs)[0])
    if has_prefs:
        pref_limit = total // 3
        disc_limit = total // 3 if style_list else 0
    else:
        pref_limit = 0
        disc_limit = max(1, round(total * dc.discovery_pool_fraction)) if style_list else 0
    # Floor at 0 (not min-1) since this is the remainder bucket — if the other
    # buckets legitimately take the whole pool, affinity gets nothing. Without
    # this floor a negative value would be bound straight into SQL's LIMIT,
    # where SQLite treats negative as "no limit".
    affinity_limit = max(0, total - disc_limit - pref_limit)

    vinyl_filter = _VINYL_FILTER if dc.vinyl_only else ""
    affinity = pd.read_sql(
        _CANDIDATE_SQL.format(
            owned_exclusion=_exclusions(config),
            vinyl_filter=vinyl_filter,
            shuffle_key=_shuffle(),
        ),
        conn,
        params=[dc.genre, affinity_limit],
    )
    affinity["bucket"] = "affinity"

    discovery = pd.DataFrame()
    if style_list:
        style_placeholders = ",".join("?" * len(style_list))
        discovery = pd.read_sql(
            _STYLE_MATCH_SQL.format(
                style_placeholders=style_placeholders,
                owned_exclusion=_exclusions(config),
                shuffle_key=_shuffle(),
                min_style_matches=min_style_matches,
                max_release_styles=dc.max_release_styles,
                vinyl_filter=vinyl_filter,
            ),
            conn,
            params=[dc.genre, *style_list, disc_limit],
        )
    discovery["bucket"] = "discovery"

    preference = _query_preference_bucket(conn, config, user_prefs, pref_limit)
    preference["bucket"] = "preference"

    # Concat order matters: drop_duplicates keeps the first occurrence, so a
    # release qualifying for several buckets is attributed to the narrowest
    # one (preference, then discovery) rather than being absorbed by affinity.
    # Empty buckets are left out: pandas counts their (all-missing) columns
    # when picking dtypes, which would turn release_id into float64 and write
    # ids like "3772.0" to candidates.csv.
    frames = [f for f in (preference, discovery, affinity) if not f.empty]
    df = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["release_id"])
        .reset_index(drop=True)
        if frames
        else pd.DataFrame()
    )
    logger.info(
        "Raw candidate pool: %s releases (%s affinity, %s discovery, %s preference)",
        len(df),
        len(affinity),
        len(discovery),
        len(preference),
    )
    return df


def _batched_query(
    conn: sqlite3.Connection,
    query_template: str,
    ids: list[int],
    batch_size: int,
) -> pd.DataFrame:
    if not ids:
        return pd.DataFrame()
    frames = []
    for i in range(0, len(ids), batch_size):
        batch = ids[i : i + batch_size]
        placeholders = ",".join("?" * len(batch))
        sql = query_template.format(placeholders=placeholders)
        frames.append(pd.read_sql(sql, conn, params=batch))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _enrich_candidates(
    conn: sqlite3.Connection,
    df: pd.DataFrame,
    config: AppConfig,
) -> pd.DataFrame:
    """Attach display columns (styles, artist/label names and IDs) to the candidate pool.

    affinity_score and style_match_count are already set by the SQL queries and
    are preserved as-is — each bucket's ranking signal comes from its own query.
    """
    if df.empty:
        return df

    batch = config.discover.sql_batch_size
    ids = df["release_id"].astype(int).tolist()

    styles_df = _batched_query(
        conn,
        "SELECT release_id, style FROM release_style WHERE release_id IN ({placeholders})",
        ids,
        batch,
    )
    artists_df = _batched_query(
        conn,
        "SELECT release_id, artist_id, artist_name FROM release_artist "
        "WHERE release_id IN ({placeholders}) AND extra = 0",
        ids,
        batch,
    )
    labels_df = _batched_query(
        conn,
        "SELECT release_id, label_id, label_name FROM release_label "
        "WHERE release_id IN ({placeholders})",
        ids,
        batch,
    )

    styles_map = styles_df.groupby("release_id")["style"].apply(list).to_dict()
    artist_names_map = artists_df.groupby("release_id")["artist_name"].apply(list).to_dict()
    artist_ids_map = artists_df.groupby("release_id")["artist_id"].apply(list).to_dict()
    label_names_map = labels_df.groupby("release_id")["label_name"].apply(list).to_dict()
    label_ids_map = labels_df.groupby("release_id")["label_id"].apply(list).to_dict()

    df = df.copy()
    df["styles"] = df["release_id"].map(lambda x: styles_map.get(x, []))
    df["artists"] = df["release_id"].map(lambda x: artist_names_map.get(x, []))
    df["artist_ids"] = df["release_id"].map(lambda x: artist_ids_map.get(x, []))
    df["labels"] = df["release_id"].map(lambda x: label_names_map.get(x, []))
    df["label_ids"] = df["release_id"].map(lambda x: label_ids_map.get(x, []))

    # Each bucket keeps the order its own query produced (score picks each
    # bucket's quota from the top). Only affinity needs sorting here; the
    # stable sort leaves discovery/preference rows (affinity_score 0) in SQL
    # order. Re-sorting by style_match_count here would undo discovery's
    # share-based ranking and bring back "most tags wins".
    return df.sort_values("affinity_score", ascending=False, kind="stable").reset_index(
        drop=True
    )


def discover_candidates(
    config: AppConfig,
    *,
    force: bool = False,
    user_prefs: UserPreferences | None = None,
) -> Path:
    """Build candidate pool and write ``exports/candidates.csv``.

    The discovery bucket always matches against styles learned from the
    collection/wantlist (see :func:`_profile_styles`). Explicit wizard picks
    go to their own preference bucket instead, so they add representation
    alongside the collection-derived signal rather than replacing it.
    """
    out_path = config.paths.candidates_file
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.is_file() and not force:
        logger.info("Candidates cache at %s (use --force to rebuild)", out_path)
        return out_path

    if not config.paths.db_path.is_file():
        raise FileNotFoundError(f"SQLite DB not found: {config.paths.db_path}")

    profile = _load_profile(config)
    artist_scores, label_scores, owned_releases = _build_base_scores(profile, config)
    logger.info(
        "Profile: %s releases | %s artists | %s labels",
        len(owned_releases),
        len(artist_scores),
        len(label_scores),
    )

    conn = sqlite3.connect(config.paths.db_path)
    try:
        owned_release_set, owned_master_set = load_owned_sets(profile, conn)
        logger.info(
            "Excluding %s owned releases and %s owned masters",
            len(owned_release_set),
            len(owned_master_set),
        )
        _expand_label_families(conn, label_scores, config)
        _expand_cross_affinity(conn, artist_scores, label_scores, config)
        owned_artist_set = {
            int(aid) for row in profile for aid in (row.get("artist_ids") or [])
        }
        _load_temp_tables(
            conn,
            artist_scores,
            label_scores,
            owned_release_set,
            owned_master_set,
            owned_artist_set,
        )
        style_list = _profile_styles(conn, profile, config)
        min_style_matches = config.discover.min_style_match_count
        df = _query_all_electronic(
            conn,
            config,
            style_list=style_list,
            min_style_matches=min_style_matches,
            user_prefs=user_prefs,
        )
        before_owned = len(df)
        df = filter_owned_releases(df, owned_release_set, owned_master_set, conn=conn)
        if before_owned != len(df):
            logger.info(
                "Post-query owned filter: %s → %s releases", before_owned, len(df)
            )
        df = _enrich_candidates(conn, df, config)
    finally:
        conn.close()

    # Serialize list columns as JSON strings for CSV
    export = df.copy()
    for col in ("styles", "artists", "artist_ids", "labels", "label_ids"):
        if col in export.columns:
            export[col] = export[col].apply(
                lambda v: json.dumps(v if isinstance(v, list) else list(v or []))
            )

    export.to_csv(out_path, index=False)
    logger.info("Wrote %s candidates to %s", len(export), out_path)
    return out_path
