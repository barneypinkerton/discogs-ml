"""Tests for the notebook helpers (report/notebook.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from discogs_recommender.report import notebook as nb


@pytest.mark.parametrize(("stem", "expected"), [
    ("Wheelman - Tripped", ("Wheelman", "Tripped")),
    ("Fio Fa - Fio Fa - You Think - 02 Kayaki", ("Fio Fa", "Kayaki")),
    ("Little Mike - 11th and Broadway", ("Little Mike", "11th and Broadway")),
    ("36. Housey Doingz - Brothers (original mix)", ("Housey Doingz", "Brothers (original mix)")),
    ("02-Max Hyber - Visual Reality", ("Max Hyber", "Visual Reality")),
    ("DJ Enrico Presents Amtraxx – Funky", ("DJ Enrico Presents Amtraxx", "Funky")),
])
def test_split_track_name(stem, expected) -> None:
    assert nb._split_track_name(stem) == expected


RUN = """INFO discogs_recommender.pipeline: Running stage: sync_profile
INFO discogs_recommender.profile.sync: Collection releases: 196
INFO discogs_recommender.profile.sync: Wantlist releases: 157
INFO discogs_recommender.pipeline: Running stage: discover
INFO discogs_recommender.recommend.discover: Raw candidate pool: 44246 releases (1 affinity)
INFO discogs_recommender.pipeline: Running stage: score
INFO discogs_recommender.recommend.score: Dropped 95 previously shown candidates (1 → 2)
INFO discogs_recommender.recommend.score: Selected 500 final recommendations
INFO discogs_recommender.pipeline: Running stage: audio_rank
INFO discogs_recommender.audio.rank: Screening 296 releases with audio (0 already scored)
INFO discogs_recommender.audio.rank: Wrote top 10 audio-ranked recommendations to /x/top10_v21.csv
"""


def test_run_summary_reads_old_and_new_stage_names() -> None:
    t = nb.run_summary(RUN).set_index("stage")["this run"]
    assert t["sync_profile"] == "collection 196 · wantlist 157"
    assert t["discover"] == "candidate pool 44,246"
    assert "already shown 95" in t["select"] and "shortlist 500" in t["select"]  # logged as "score"
    assert "with audio 296" in t["audio_rank"] and "final list 10" in t["audio_rank"]
    assert nb.logged_final_list(RUN) == Path("/x/top10_v21.csv")


def test_favourite_records_fill_details_from_profile() -> None:
    releases = [{"release_id": 7, "title": "Water", "artist_names": ["Rithma"], "label_names": ["Tweekin", "Tweekin"],
                 "year": 2000, "styles": ["House"]}]
    (r,) = nb.favourite_records([(7, "https://youtu.be/abcdefghijk", "odd")], releases)
    assert (r["title"], r["artist"], r["meta"], r["note"]) == ("Water", "Rithma", "Tweekin · 2000 · House", "odd")
    assert r["discogs_url"] == "https://www.discogs.com/release/7"


def test_keeper_tables_count_kept_picks(tmp_path: Path) -> None:
    (tmp_path / "top10").mkdir()
    pd.DataFrame({"release_id": [1, 2, 3], "bucket": ["affinity", "discovery", "affinity"]}).to_csv(
        tmp_path / "top10" / "top10_v15.csv", index=False)
    pd.DataFrame({"release_id": [9], "bucket": ["affinity"]}).to_csv(tmp_path / "top10" / "top10_v3.csv", index=False)
    k = nb.keeper_tables(tmp_path, [{"release_id": 1}, {"release_id": 2}])
    assert len(k["picks"]) == 3  # lists before v15 are ignored
    assert k["by_route"].loc["affinity", "kept"] == 1 and k["by_route"].loc["discovery", "kept %"] == 100


def test_clean_name_drops_discogs_suffix_only() -> None:
    assert nb.clean_name("Border Patrol (3)") == "Border Patrol"
    assert nb.clean_name("Mr. C") == "Mr. C"
    assert nb.clean_name("Brothers (original mix)") == "Brothers (original mix)"



def test_cover_art_is_empty_without_a_picture(tmp_path: Path) -> None:
    assert nb.cover_art(tmp_path / "missing.mp3") == ""
    (tmp_path / "noart.mp3").write_bytes(b"not really audio")
    assert nb.cover_art(tmp_path / "noart.mp3") == ""
