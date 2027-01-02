"""Tests for the weekly review email and spreadsheet (nothing is sent)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from discogs_recommender.report import review_email as re_


@pytest.fixture
def top() -> pd.DataFrame:
    return pd.DataFrame({
        "release_id": [7, 8],
        "artists": ['["Chris Stussy"]', '["Drivetrain"]'],
        "title": ["Take A Leap Of Faith", "Primeval <Education>"],
        "labels": ['["PIV"]', '["Detroit Underground"]'],
        "released": ["2019-01-01", "2016"], "country": ["Netherlands", "US"],
        "styles": ['["Tech House"]', '["Techno"]'], "bucket": ["affinity", "discovery"],
        "audio_percentile": [72.0, 63.0], "want_count": [300, None], "have_count": [75, None],
        "youtube_url": ["https://youtu.be/a", ""], "discogs_url": ["https://www.discogs.com/release/7", ""],
    })


@pytest.fixture
def settings() -> re_.EmailSettings:
    return re_.EmailSettings("me@gmail.com", "app-password", "me@gmail.com")


def test_settings_come_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("GMAIL_ADDRESS", "GMAIL_APP_PASSWORD", "REVIEW_EMAIL_TO"):
        monkeypatch.delenv(k, raising=False)
    assert re_.email_settings() is None  # not set up -> skip, not an error
    monkeypatch.setenv("GMAIL_ADDRESS", "me@gmail.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "abcd efgh ijkl mnop")  # Google shows it with spaces
    s = re_.email_settings()
    assert s.password == "abcdefghijklmnop" and s.recipient == "me@gmail.com"
    monkeypatch.setenv("REVIEW_EMAIL_TO", "other@example.com")
    assert re_.email_settings().recipient == "other@example.com"


def test_review_email_lists_every_record_with_links(top, settings, tmp_path: Path) -> None:
    xlsx = re_.write_review_xlsx(top, tmp_path / "r.xlsx")
    msg = re_.build_review_email(top, settings, run_date=date(2026, 12, 25), attachment=xlsx)
    assert msg["Subject"] == "Discogs: 2 new records to review — Fri 25 Dec"
    html = msg.get_body(preferencelist=("html",)).get_content()
    assert "Take A Leap Of Faith" in html and "https://youtu.be/a" in html
    assert "Primeval &lt;Education&gt;" in html  # escaped, not raw HTML
    assert "300 / 75" in html  # want / have
    text = msg.get_body(preferencelist=("plain",)).get_content()
    assert "1. Chris Stussy – Take A Leap Of Faith" in text
    attachments = list(msg.iter_attachments())
    assert [a.get_filename() for a in attachments] == ["r.xlsx"]


def test_review_spreadsheet_has_links_and_keep_dropdown(top, tmp_path: Path) -> None:
    import openpyxl

    ws = openpyxl.load_workbook(re_.write_review_xlsx(top, tmp_path / "r.xlsx"))["Review"]
    headers = [c.value for c in ws[1]]
    assert headers[headers.index("Keep?")] == "Keep?"
    assert ws.cell(2, headers.index("YouTube") + 1).hyperlink.target == "https://youtu.be/a"
    assert ws.cell(3, headers.index("Want") + 1).value is None  # unknown counts stay blank
    assert any("N2:N3" in str(dv.sqref) for dv in ws.data_validations.dataValidation)


def test_failure_email_carries_the_end_of_the_log(settings, tmp_path: Path) -> None:
    log = tmp_path / "weekly.log"
    log.write_text("\n".join(f"line {i}" for i in range(100)) + "\nRuntimeError: boom\n")
    body = re_.build_failure_email(log, settings, lines=5).get_content()
    assert "RuntimeError: boom" in body and "line 0\n" not in body


def test_release_year_skips_missing_values() -> None:
    from discogs_recommender.report.review_email import release_year

    assert [release_year(v) for v in ("2000-05-01", 2000, 2000.0, float("nan"), None, "")] == \
        ["2000", "2000", "2000", "", "", ""]
