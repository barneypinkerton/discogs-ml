"""Helpers for analysis_workbook.ipynb, so the notebook shows results, not plumbing."""

from __future__ import annotations

import html
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from urllib.parse import quote_plus

import numpy as np
import pandas as pd

# Greys, as in the Apple Music Tableau dashboards.
INK, MUTED, SILVER = "#1b1b1b", "#5c6068", "#a7acad"
GREYS = [[0, "#c4c8cb"], [1, "#33373d"]]      # bars: light = less
GREYS_SOFT = [[0, "#dcdfe2"], [1, "#6e7680"]]  # map points, kept lighter than the highlighted ones


def clean_name(name: str) -> str:
    """Drop Discogs' disambiguation suffix: 'Border Patrol (3)' -> 'Border Patrol'."""
    return re.sub(r"\s\(\d+\)$", "", name)


# ── Collection DNA ────────────────────────────────────────────────────────────

def weighted_counts(releases: list[dict], *, wantlist_weight: float = 1.5) -> dict[str, pd.Series]:
    """Style, label and year counts over collection + wantlist (wantlist weighted up)."""
    styles, labels, years = defaultdict(float), defaultdict(float), defaultdict(float)
    for r in releases:
        w = 1.0 if r.get("source") == "collection" else wantlist_weight
        for s in r.get("styles") or []:
            styles[s] += w
        for lab in r.get("label_names") or []:
            labels[lab] += w
        y = r.get("year")
        if y and 1970 <= int(y) <= datetime.now().year:
            years[int(y)] += w
    return {
        "styles": pd.Series(styles).sort_values(ascending=False),
        "labels": pd.Series(labels).sort_values(ascending=False),
        "years": pd.Series(years).sort_index(),
    }


def bar(series: pd.Series, title: str, *, horizontal: bool = True, top: int | None = None):
    import plotly.express as px

    s = series.head(top) if top else series
    df = s.rename_axis("name").reset_index(name="weight")
    fig = (px.bar(df, x="weight", y="name", orientation="h", color="weight", color_continuous_scale=GREYS)
           if horizontal else px.bar(df, x="name", y="weight", color="weight", color_continuous_scale=GREYS))
    fig.update_layout(title=title, coloraxis_showscale=False, plot_bgcolor="white", paper_bgcolor="white",
                      font_color=INK, height=max(360, 22 * len(df)) if horizontal else 360,
                      xaxis_title=None, yaxis_title=None,
                      yaxis={"categoryorder": "total ascending"} if horizontal else None)
    return fig


# ── Taste profile ─────────────────────────────────────────────────────────────

def profile_similarities(profile_path: Path) -> pd.DataFrame:
    """Each profile track's cosine similarity to the centre of the *other* tracks."""
    d = np.load(profile_path)
    x = d["embeddings"].astype(np.float64)
    names = [Path(str(f)).stem for f in d["filenames"]]
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    n, total = len(x), x.sum(axis=0)
    sims = [float(unit(x[i]) @ unit((total - x[i]) / (n - 1))) for i in range(n)]
    parts = [_split_track_name(nm) for nm in names]
    return (pd.DataFrame({"artist": [a for a, _ in parts], "track": [t for _, t in parts], "similarity": sims,
                          "file": [Path(str(f)).name for f in d["filenames"]]})
            .sort_values("similarity", ascending=False, ignore_index=True))


def cover_art(audio_path: Path, *, size: int = 360) -> str:
    """The album art embedded in an audio file, as a small JPEG data URI ('' if there is none)."""
    import base64
    import io

    try:
        from mutagen import File
        from PIL import Image

        tags = File(audio_path)
        pics = [t for t in (tags.tags.values() if tags and tags.tags else []) if getattr(t, "FrameID", "") == "APIC"]
        pics = pics or list(getattr(tags, "pictures", []))  # FLAC
        if not pics:
            return ""
        img = Image.open(io.BytesIO(pics[0].data)).convert("RGB")
        img.thumbnail((size, size))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=82)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:  # missing file, unreadable tags, no mutagen/Pillow: just show no picture
        return ""


def _split_track_name(stem: str) -> tuple[str, str]:
    """'Artist - [Release -] 02 Track' -> ('Artist', 'Track')."""
    segs = [s.strip() for s in re.split(r"\s[-–]\s", stem) if s.strip()]
    # Strip leading track numbers ("02 Kayaki", "36. Housey Doingz", "02-Max
    # Hyber") but not numbers that are part of a title ("11th and Broadway").
    artist = re.sub(r"^\d{1,3}(?:[\.\-]\s*|\s+)", "", segs[0]) if segs else stem
    track = re.sub(r"^\d{1,3}(?:[\.\)]\s*|\s+)", "", segs[-1]) if len(segs) > 1 else stem
    return artist, track


def map_coordinates(sims: pd.DataFrame) -> pd.DataFrame:
    """x/y for the profile map: radius is the true angular distance from the centre, angle is only spacing."""
    theta = np.arccos(np.clip(sims["similarity"].to_numpy(), -1, 1))
    angle = np.arange(len(sims)) * np.pi * (3 - np.sqrt(5))
    return sims.assign(x=theta * np.cos(angle), y=theta * np.sin(angle))


def profile_map(sims: pd.DataFrame, *, highlight: int = 3):
    """Every profile track placed by its distance from the centre (angle is just spacing)."""
    import plotly.graph_objects as go

    m = map_coordinates(sims)
    x, y = m["x"].to_numpy(), m["y"].to_numpy()
    label = sims["artist"] + " – " + sims["track"]
    fig = go.Figure()
    fig.add_scatter(x=x[highlight:], y=y[highlight:], mode="markers", name="Profile tracks",
                    marker=dict(size=9, color=sims["similarity"][highlight:], colorscale=GREYS_SOFT),
                    text=label[highlight:], hovertemplate="%{text}<extra></extra>")
    fig.add_scatter(x=x[:highlight], y=y[:highlight], mode="markers", name=f"Most typical {highlight}",
                    marker=dict(size=14, color=INK), text=label[:highlight],
                    hovertemplate="%{text}<extra></extra>")
    fig.add_scatter(x=[0], y=[0], mode="markers", name="Centre", hoverinfo="skip",
                    marker=dict(symbol="x", size=14, color=MUTED))
    fig.update_layout(title="Taste profile — distance from the centre", height=520, plot_bgcolor="white", font_color=INK,
                      paper_bgcolor="white", xaxis=dict(visible=False),
                      yaxis=dict(visible=False, scaleanchor="x"), legend=dict(orientation="h", y=1.05))
    return fig


# ── Record cards ──────────────────────────────────────────────────────────────

def _yt_id(url: str) -> str:
    m = re.search(r"(?:v=|youtu\.be/|embed/)([\w-]{11})", url or "")
    return m.group(1) if m else ""


def cards(records: list[dict]):
    """A grid of cards: title, artist, meta line, optional note, picture (image_url or the YouTube
    thumbnail), Discogs link."""
    from IPython.display import HTML

    e = html.escape
    out = []
    for r in records:
        yt = r.get("youtube_url") or ""
        vid = _yt_id(yt)
        if r.get("image_url"):  # album art: keep it square
            thumb = (f'<a href="{e(yt)}" target="_blank"><img src="{e(r["image_url"])}" style="width:100%;'
                     f'aspect-ratio:1/1;object-fit:cover;border-radius:8px;margin-bottom:10px"></a>')
        else:
            thumb = (f'<a href="{e(yt)}" target="_blank"><img src="https://img.youtube.com/vi/{vid}/mqdefault.jpg" '
                     f'style="width:100%;height:170px;object-fit:cover;border-radius:8px;margin-bottom:10px"></a>'
                     if vid else "")
        link = (f'<a href="{e(r["discogs_url"])}" target="_blank" style="color:#b4b8bb;font-size:12px">'
                f'Discogs →</a>' if r.get("discogs_url") else
                f'<a href="{e(yt)}" target="_blank" style="color:#b4b8bb;font-size:12px">YouTube →</a>' if yt else "")
        note = (f'<div style="color:#b4b8bb;font-style:italic;font-size:13px;margin-top:6px">{e(r["note"])}</div>'
                if r.get("note") else "")
        out.append(
            '<div style="background:#2f3237;border-radius:10px;padding:14px">' + thumb
            + f'<div style="font-size:16px;font-weight:700;color:#f1f3f5">{e(r.get("title", ""))}</div>'
            + f'<div style="font-size:14px;color:#b4b8bb">{e(r.get("artist", ""))}</div>'
            + f'<div style="font-size:12px;color:#8d949b;margin-top:4px">{e(r.get("meta", ""))}</div>'
            + note + f'<div style="margin-top:8px">{link}</div></div>')
    return HTML('<div style="font-family:system-ui,sans-serif;max-width:920px;display:grid;'
                'grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:16px">' + "".join(out) + "</div>")


def youtube_search(artist: str, track: str) -> str:
    return "https://www.youtube.com/results?search_query=" + quote_plus(f"{artist} {track}")


def favourite_records(favourites: list[tuple[int, str, str]], releases: list[dict]) -> list[dict]:
    """(release_id, youtube_url, note) -> card records, details from the synced Discogs profile."""
    by_id = {r["release_id"]: r for r in releases}
    out = []
    for rid, yt, note in favourites:
        r = by_id.get(rid, {})
        meta = " · ".join(x for x in (", ".join(dict.fromkeys(map(clean_name, r.get("label_names") or []))),
                                      str(r.get("year") or ""), ", ".join(r.get("styles") or [])) if x and x != "0")
        out.append({"title": r.get("title", f"Release {rid}"), "artist": ", ".join(map(clean_name, r.get("artist_names") or [])),
                    "meta": meta, "note": note, "youtube_url": yt,
                    "discogs_url": f"https://www.discogs.com/release/{rid}"})
    return out


# ── The weekly run ────────────────────────────────────────────────────────────

_STAGE_ALIASES = {"score": "select"}  # logs from before the Jan 2027 rename

# stage -> [(label, regex with one group)]: the numbers worth reading from each stage.
_MILESTONES = {
    "sync_profile": [("collection", r"Collection releases: (\d+)"), ("wantlist", r"Wantlist releases: (\d+)")],
    "discover": [("candidate pool", r"Raw candidate pool: ([\d,]+) releases")],
    "select": [("already shown", r"Dropped (\d+) previously shown"),
               ("already heard", r"Dropped (\d+) already audio-scored"),
               ("shortlist", r"(?:Selected a shortlist of|Selected) (\d+)")],
    "audio_rank": [("with audio", r"Screening (\d+) releases"),
                   ("shortlisted", r"Shortlisted (\d+) of"),
                   ("cleared the floor", r"Audio floor .*?: (\d+) pass"),
                   ("final list", r"Wrote top (\d+) audio-ranked")],
}
_STAGE_TEXT = {
    "sync_profile": "Pull collection + wantlist from Discogs",
    "discover": "Build the candidate pool from the local catalogue",
    "select": "Pick the shortlist; skip anything already shown or heard",
    "audio_rank": "Listen, rank by sound + want/have, pick the final list",
}


def latest_weekly_log(logs_dir: Path) -> tuple[Path | None, str]:
    """The newest weekly.log containing a real run, and that run's text."""
    for path in sorted(logs_dir.glob("*/weekly.log"), reverse=True):
        text = path.read_text(errors="replace")
        if "Running stage:" in text:
            return path, text.split("=== weekly run")[-1]
    return None, ""


def milestones(run_text: str) -> dict[str, dict[str, int]]:
    """stage -> {label: number} for the milestones found in a weekly run's log."""
    chunks: dict[str, str] = defaultdict(str)
    current = None
    for line in run_text.splitlines():
        m = re.search(r"Running stage: (\w+)", line)
        if m:
            current = _STAGE_ALIASES.get(m.group(1), m.group(1))
        if current:
            chunks[current] += line + "\n"
    out: dict[str, dict[str, int]] = {}
    for stage, patterns in _MILESTONES.items():
        out[stage] = {}
        for label, pattern in patterns:
            m = re.search(pattern, chunks.get(stage, ""))
            if m:
                out[stage][label] = int(m.group(1).replace(",", ""))
    return out


def run_summary(run_text: str) -> pd.DataFrame:
    """One row per stage with its key numbers, read from a weekly run's log."""
    rows = []
    for stage, found in milestones(run_text).items():
        text = " · ".join(f"{label} {n:,}" for label, n in found.items()) or "—"
        rows.append({"stage": stage, "what it does": _STAGE_TEXT[stage], "this run": text})
    return pd.DataFrame(rows)


def logged_final_list(run_text: str) -> Path | None:
    m = re.search(r"Wrote top \d+ audio-ranked recommendations to (\S+)", run_text)
    return Path(m.group(1)) if m else None


def funnel(releases: list[dict], exports_dir: Path, final_list: Path | None) -> pd.DataFrame:
    """How many records survive each step, with the route mix at each."""
    def mix(df):
        return ", ".join(f"{b} {n:,}" for b, n in df["bucket"].value_counts().items()) if "bucket" in df else ""
    shortlist = exports_dir / "shortlist.csv"
    if not shortlist.is_file():
        shortlist = exports_dir / "recommendations.csv"  # name before Jan 2027
    rows = [{"step": "My collection + wantlist", "records": len(releases), "routes": ""}]
    for step, path in (("Candidate pool (discover)", exports_dir / "candidates.csv"),
                       ("Shortlist (select)", shortlist), ("Final list (audio_rank)", final_list)):
        if path and path.is_file():
            df = pd.read_csv(path)
            rows.append({"step": step, "records": len(df), "routes": mix(df)})
    return pd.DataFrame(rows)


# ── Keepers ───────────────────────────────────────────────────────────────────

TECH_LISTS, TECH_FROM = (16, 17), "2026-12-23"  # lists scored against the tech-embedz profile


def load_lists(exports_dir: Path, releases: list[dict]) -> pd.DataFrame:
    """Every pick from every top-10 list, with its list, date, profile and whether I kept it."""
    kept_ids = {r["release_id"] for r in releases}
    tops = sorted((exports_dir / "top10").glob("top10_v*.csv"), key=lambda p: int(p.stem.split("_v")[-1]))
    frames = []
    for p in tops:
        v = int(p.stem.split("_v")[-1])
        made = datetime.fromtimestamp(p.stat().st_mtime)
        t = pd.read_csv(p)
        t.insert(0, "rank", range(1, len(t) + 1))
        t["version"], t["run"], t["list"], t["list_date"] = v, f"v{v}", made.strftime("%a %d %b"), made.date()
        t["profile"] = "tech" if v in TECH_LISTS or made >= pd.Timestamp(TECH_FROM) else "collection"
        t["kept"] = t["release_id"].isin(kept_ids)
        frames.append(t)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def keeper_tables(exports_dir: Path, releases: list[dict], *, first_list: int = 15) -> dict[str, pd.DataFrame]:
    """How many picks from each weekly list are now on the wantlist or in the collection.
    Lists before ``first_list`` came from early versions of the pipeline and are left out."""
    keep = load_lists(exports_dir, releases)
    keep = keep[keep["version"] >= first_list].reset_index(drop=True)

    def rate(g):
        out = g["kept"].agg(kept="sum", of="size")
        out["kept %"] = (100 * out["kept"] / out["of"]).round(0).astype(int)
        return out
    return {
        "picks": keep,
        "by_list": rate(keep.groupby(["run", "list", "profile"], sort=False)).reset_index(),
        "by_profile": rate(keep.groupby("profile")),
        "by_route": rate(keep.groupby("bucket")),
    }
