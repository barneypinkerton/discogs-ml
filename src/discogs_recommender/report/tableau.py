"""Flat CSVs for the Tableau dashboards (Tableau Public reads files, not this project's JSON/NPZ).

One file per grain, all keyed on ``release_id`` where that applies, so Tableau
relationships do the joining:

- ``releases.csv``       one row per record in my collection or wantlist
- ``release_styles.csv`` one row per record × style (a record has 1–4 styles)
- ``profile_tracks.csv`` one row per taste-profile track, with map x/y
- ``picks.csv``          one row per record on any weekly top-10 list
- ``runs.csv``           one row per weekly run × stage × milestone
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from discogs_recommender.report import notebook as nb


def _names(value) -> str:
    """'["A", "B"]' (as written by the pipeline) -> 'A, B', Discogs suffixes dropped."""
    try:
        items = json.loads(value) if isinstance(value, str) else []
    except json.JSONDecodeError:
        items = [value]
    return ", ".join(nb.clean_name(str(x)) for x in items)


def releases_tables(releases: list[dict], *, wantlist_weight: float = 1.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, styles = [], []
    for r in releases:
        w = 1.0 if r.get("source") == "collection" else wantlist_weight
        year = int(r["year"]) if r.get("year") else None
        rows.append({
            "release_id": r["release_id"], "title": r.get("title", ""),
            "artist": ", ".join(map(nb.clean_name, r.get("artist_names") or [])),
            "label": nb.clean_name((r.get("label_names") or [""])[0]),
            "year": year, "decade": f"{year // 10 * 10}s" if year else None,
            "source": r.get("source"), "weight": w,
            "discogs_url": f"https://www.discogs.com/release/{r['release_id']}",
        })
        styles += [{"release_id": r["release_id"], "style": s, "source": r.get("source"), "weight": w,
                    "year": year, "decade": f"{year // 10 * 10}s" if year else None}
                   for s in r.get("styles") or []]
    df = pd.DataFrame(rows)
    df["year"] = df["year"].astype("Int64")
    df["top_label"] = _top(df, "label", 15)
    st = pd.DataFrame(styles, columns=["release_id", "style", "source", "weight", "year", "decade"])
    st["year"] = st["year"].astype("Int64")
    st["top_style"] = _top(st, "style", 15)
    st["top10_style"] = _top(st, "style", 10)
    return df, st


def _top(df: pd.DataFrame, col: str, n: int) -> pd.Series:
    """'yes' for rows whose ``col`` is among the n with the most weight (ties broken by name)."""
    totals = df[df[col].astype(bool)].groupby(col)["weight"].sum().reset_index()
    best = set(totals.sort_values(["weight", col], ascending=[False, True]).head(n)[col])
    return df[col].isin(best).map({True: "yes", False: "no"})


def picks_table(exports_dir: Path, releases: list[dict], *, first_list: int = 15) -> pd.DataFrame:
    t = nb.load_lists(exports_dir, releases)
    if t.empty:
        return t
    have = pd.to_numeric(t["have_count"], errors="coerce").astype("Int64")
    want = pd.to_numeric(t["want_count"], errors="coerce").astype("Int64")
    out = pd.DataFrame({
        "version": t["version"], "list_date": t["list_date"], "rank": t["rank"],
        "profile": t["profile"],
        "in_keeper_stats": (t["version"] >= first_list).map({True: "yes", False: "no"}),
        "route": t["bucket"], "release_id": t["release_id"], "title": t["title"],
        "artist": t["artists"].map(_names), "label": t["labels"].map(lambda v: _names(v).split(", ")[0]),
        "styles": t["styles"].map(_names), "country": t.get("country"),
        "year": pd.to_numeric(t["released"].astype(str).str[:4], errors="coerce").astype("Int64"),
        "audio_percentile": t.get("audio_percentile"), "audio_similarity": t.get("audio_sim"),
        "have": have, "want": want,
        "want_per_have": (want / have.where(have > 0)).astype(float).round(2),
        "kept": t["kept"].astype(int), "outcome": t["kept"].map({True: "kept", False: "passed"}),
        "image_url": t.get("image_url"), "discogs_url": t.get("discogs_url"),
        "youtube_url": t.get("youtube_url"),
    })
    return out


def runs_table(logs_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(logs_dir.glob("*/weekly.log")):
        text = path.read_text(errors="replace")
        if "Running stage:" not in text:
            continue
        for stage, found in nb.milestones(text.split("=== weekly run")[-1]).items():
            rows += [{"run_date": path.parent.name, "stage": stage, "milestone": label, "value": n}
                     for label, n in found.items()]
    return pd.DataFrame(rows, columns=["run_date", "stage", "milestone", "value"])


def export(cfg, out_dir: Path) -> dict[str, int]:
    """Write every table to ``out_dir``; returns {file name: row count}."""
    profile = json.loads(cfg.paths.profile_releases.read_text())
    releases = profile["releases"]
    rel, styles = releases_tables(releases)
    sims = nb.map_coordinates(nb.profile_similarities(cfg.paths.taste_profile).drop(columns="file"))
    sims.insert(0, "rank", range(1, len(sims) + 1))
    sims["typical"] = (sims["rank"] <= 3).map({True: "yes", False: "no"})
    sims["map_label"] = sims["track"].str.replace(r"\s*[\(\[].*$", "", regex=True).where(sims["rank"] <= 3, "")
    tables = {
        "releases.csv": rel,
        "release_styles.csv": styles,
        "profile_tracks.csv": sims.round({"similarity": 4, "x": 4, "y": 4}),
        "picks.csv": picks_table(cfg.paths.exports_dir, releases),
        "runs.csv": runs_table(cfg.paths.data_root / "logs"),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out_dir / name, index=False)
    return {name: len(df) for name, df in tables.items()}
