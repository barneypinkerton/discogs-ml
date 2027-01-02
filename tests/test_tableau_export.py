"""Tests for the Tableau CSV export (report/tableau.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from discogs_recommender.report import tableau


RELEASES = [
    {"release_id": 1, "title": "Water", "artist_names": ["Rithma"], "label_names": ["Tweekin (2)"], "year": 2000,
     "styles": ["House", "Deep House"], "source": "wantlist"},
    {"release_id": 2, "title": "Regulate", "artist_names": ["Demon"], "label_names": [], "year": None,
     "styles": [], "source": "collection"},
]


def test_releases_tables_one_row_per_record_and_per_style() -> None:
    rel, styles = tableau.releases_tables(RELEASES)
    assert list(rel["label"]) == ["Tweekin", ""] and list(rel["weight"]) == [1.5, 1.0]
    assert rel.loc[0, "decade"] == "2000s" and pd.isna(rel.loc[1, "year"])
    assert list(styles["style"]) == ["House", "Deep House"] and set(styles["release_id"]) == {1}
    assert list(styles["decade"]) == ["2000s", "2000s"] and list(styles["top_style"]) == ["yes", "yes"]
    assert list(rel["top_label"]) == ["yes", "no"]  # a blank label never counts as a top label


def test_picks_table_reads_every_list(tmp_path: Path) -> None:
    (tmp_path / "top10").mkdir()
    cols = dict(bucket=["affinity"], title=["Water"], artists=['["Rithma"]'], labels=['["Tweekin (2)"]'],
                styles=['["House"]'], released=["2000-05-01"], have_count=[10], want_count=[40])
    pd.DataFrame({"release_id": [1], **cols}).to_csv(tmp_path / "top10" / "top10_v3.csv", index=False)
    pd.DataFrame({"release_id": [9], **cols}).to_csv(tmp_path / "top10" / "top10_v21.csv", index=False)
    t = tableau.picks_table(tmp_path, RELEASES)
    assert list(t["version"]) == [3, 21] and list(t["kept"]) == [1, 0]
    assert list(t["outcome"]) == ["kept", "passed"] and list(t["in_keeper_stats"]) == ["no", "yes"]
    assert t.loc[0, "label"] == "Tweekin" and t.loc[0, "year"] == 2000 and t.loc[0, "want_per_have"] == 4.0


def test_runs_table_reads_milestones(tmp_path: Path) -> None:
    (tmp_path / "2026-12-25").mkdir()
    (tmp_path / "2026-12-25" / "weekly.log").write_text(
        "=== weekly run\nINFO x: Running stage: discover\nINFO x: Raw candidate pool: 44,246 releases\n")
    (tmp_path / "2026-12-22").mkdir()
    (tmp_path / "2026-12-22" / "weekly.log").write_text("skipped: not on mains power\n")
    t = tableau.runs_table(tmp_path)
    assert t.to_dict("records") == [{"run_date": "2026-12-25", "stage": "discover",
                                     "milestone": "candidate pool", "value": 44246}]


def test_twbx_packages_a_well_formed_workbook(tmp_path: Path) -> None:
    import xml.dom.minidom
    import zipfile

    from discogs_recommender.report import twbx

    rel, styles = tableau.releases_tables(RELEASES)
    rel.to_csv(tmp_path / "releases.csv", index=False)
    styles.to_csv(tmp_path / "release_styles.csv", index=False)
    pd.DataFrame({"version": [21], "list_date": ["2026-12-25"], "rank": [1], "profile": ["tech"],
                  "in_keeper_stats": ["yes"], "route": ["affinity"], "release_id": [1], "title": ["Water"],
                  "artist": ["Rithma"], "audio_percentile": [76.7], "want_per_have": [4.0], "kept": [1],
                  "outcome": ["kept"]}).to_csv(tmp_path / "picks.csv", index=False)
    pd.DataFrame({"rank": [1], "artist": ["Wheelman"], "track": ["Tripped"], "similarity": [0.86], "x": [0.5],
                  "y": [0.0], "typical": ["yes"], "map_label": ["Tripped"]}).to_csv(tmp_path / "profile_tracks.csv",
                                                                                  index=False)
    out = twbx.build(tmp_path, tmp_path / "wb.twbx")
    with zipfile.ZipFile(out) as z:
        names = set(z.namelist())
        doc = xml.dom.minidom.parseString(z.read("wb.twb"))
    assert {"Data/tableau/picks.csv", "Data/tableau/releases.csv"} <= names
    sheets = {w.getAttribute("name") for w in doc.getElementsByTagName("worksheet")}
    dashboards = {d.getAttribute("name") for d in doc.getElementsByTagName("dashboard")}
    assert {"Top Styles", "Kept per List", "Taste Profile Map"} <= sheets and dashboards == {"Vinyl DNA", "Discoveries"}
    zoned = {z.getAttribute("name") for z in doc.getElementsByTagName("zone") if z.getAttribute("name")}
    assert zoned == sheets  # every sheet sits on a dashboard, and every dashboard zone names a real sheet
