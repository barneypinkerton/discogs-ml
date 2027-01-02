"""Email a run's review list (HTML table + spreadsheet) via Gmail SMTP.

Credentials and the recipient live in .env, never in config (the repo is
public):

    GMAIL_ADDRESS=you@gmail.com          # account the email is sent from
    GMAIL_APP_PASSWORD=xxxxxxxxxxxxxxxx  # Google app password, not your login
    REVIEW_EMAIL_TO=you@gmail.com        # optional; defaults to GMAIL_ADDRESS
"""

from __future__ import annotations

import html
import json
import os
import smtplib
import ssl
from dataclasses import dataclass
from datetime import date
from email.message import EmailMessage
from pathlib import Path

import pandas as pd

_SMTP_HOST, _SMTP_PORT = "smtp.gmail.com", 465
_XLSX_TYPE = ("application", "vnd.openxmlformats-officedocument.spreadsheetml.sheet")


@dataclass
class EmailSettings:
    sender: str
    password: str
    recipient: str


def release_year(value) -> str:
    """'2000-05-01', 2000 or 2000.0 -> '2000'; missing (None/NaN/'') -> ''."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value)
    return text[:4] if text[:4].isdigit() else ""


def email_settings() -> EmailSettings | None:
    """Read Gmail settings from the environment (.env); None if not set up."""
    sender = os.environ.get("GMAIL_ADDRESS", "").strip()
    password = os.environ.get("GMAIL_APP_PASSWORD", "").replace(" ", "").strip()
    if not sender or not password:
        return None
    recipient = os.environ.get("REVIEW_EMAIL_TO", "").strip() or sender
    return EmailSettings(sender, password, recipient)


def _text(value: object) -> str:
    """A JSON-list column ('["A", "B"]') or scalar as plain text."""
    if isinstance(value, str) and value.startswith("["):
        try:
            return ", ".join(str(v) for v in json.loads(value))
        except ValueError:
            pass
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value)


def _count(value: object) -> int | None:
    return None if value is None or pd.isna(value) else int(value)


def write_review_xlsx(top: pd.DataFrame, path: Path) -> Path:
    """The run's picks as a spreadsheet with Keep?/Notes columns to fill in."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "Review"
    headers = ["#", "Artist", "Title", "Label", "Year", "Country", "Styles", "Route",
               "Audio match %", "Want", "Have", "YouTube", "Discogs", "Keep?", "Notes", "Release ID"]
    ws.append(headers)
    link = Font(color="0563C1", underline="single")
    for i, r in enumerate(top.to_dict("records"), start=1):
        pct = r.get("audio_percentile")
        ws.append([
            i, _text(r.get("artists")), r.get("title", ""), _text(r.get("labels")),
            str(r.get("released") or "")[:4], _text(r.get("country")), _text(r.get("styles")),
            r.get("bucket", ""), None if pct is None or pd.isna(pct) else round(float(pct)),
            _count(r.get("want_count")), _count(r.get("have_count")),
            "Listen", "Open", "", "", int(r["release_id"]),
        ])
        for col, key in ((12, "youtube_url"), (13, "discogs_url")):
            url = r.get(key)
            if isinstance(url, str) and url:
                cell = ws.cell(ws.max_row, col)
                cell.hyperlink, cell.font = url, link
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F2937")
    yellow = PatternFill("solid", fgColor="FEF9C3")
    for row in ws.iter_rows(min_row=2):
        row[13].fill = row[14].fill = yellow
        for c in row:
            c.alignment = Alignment(vertical="top", wrap_text=c.column in (2, 3, 4, 7, 15))
    for i, w in enumerate([4, 24, 32, 22, 6, 12, 30, 11, 12, 7, 7, 9, 8, 10, 30, 11], start=1):
        ws.column_dimensions[get_column_letter(i)].width = w
    if ws.max_row > 1:
        dv = DataValidation(type="list", formula1='"Yes,Maybe,No"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"N2:N{ws.max_row}")
    ws.freeze_panes = "C2"
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


def build_review_email(
    top: pd.DataFrame,
    settings: EmailSettings,
    *,
    run_date: date | None = None,
    attachment: Path | None = None,
) -> EmailMessage:
    """An HTML + plain-text email listing the picks, with the spreadsheet attached."""
    run_date = run_date or date.today()
    n = len(top)
    msg = EmailMessage()
    msg["Subject"] = f"Discogs: {n} new records to review — {run_date:%a %d %b}"
    msg["From"], msg["To"] = settings.sender, settings.recipient

    plain, rows = [f"{n} new records from this week's run.", ""], []
    for i, r in enumerate(top.to_dict("records"), start=1):
        artist, title = _text(r.get("artists")), str(r.get("title", ""))
        meta = " · ".join(x for x in (_text(r.get("labels")), release_year(r.get("released")),
                                      _text(r.get("country"))) if x)
        pct = r.get("audio_percentile")
        match = "" if pct is None or pd.isna(pct) else f"{float(pct):.0f}%"
        want, have = _count(r.get("want_count")), _count(r.get("have_count"))
        demand = f"{want} / {have}" if want is not None and have is not None else ""
        yt, dg = r.get("youtube_url") or "", r.get("discogs_url") or ""
        plain += [f"{i}. {artist} – {title}", f"   {meta} | {_text(r.get('styles'))} | match {match}"
                  f" | want/have {demand}", f"   {yt}  {dg}", ""]
        e = html.escape
        title_html = f'<a href="{e(dg)}">{e(title)}</a>' if dg else e(title)
        listen = f'<a href="{e(yt)}">▶ Listen</a>' if yt else ""
        rows.append(
            f"<tr><td>{i}</td><td><b>{e(artist)}</b><br>{title_html}</td><td>{e(meta)}</td>"
            f"<td>{e(_text(r.get('styles')))}</td><td>{e(str(r.get('bucket', '')))}</td>"
            f"<td align='right'>{e(match)}</td><td align='right'>{e(demand)}</td><td>{listen}</td></tr>"
        )
    plain += ["Keep one? Add it to your Discogs wantlist. None of these will be shown again."]
    msg.set_content("\n".join(plain))

    th = "style='text-align:left;padding:6px 8px;background:#1f2937;color:#fff'"
    body = (
        "<div style='font-family:-apple-system,Segoe UI,sans-serif;font-size:14px;color:#111'>"
        f"<p>{n} new records from this week's run. Like one? Add it to your Discogs wantlist — "
        "none of these will be shown again either way.</p>"
        "<table style='border-collapse:collapse' cellpadding='6'>"
        f"<tr><th {th}>#</th><th {th}>Record</th><th {th}>Label · year · country</th>"
        f"<th {th}>Styles</th><th {th}>Route</th><th {th}>Match</th><th {th}>Want / have</th>"
        f"<th {th}></th></tr>"
        + "".join(rows)
        + "</table><p style='color:#666;font-size:12px'>Match = how many of your taste-profile tracks "
        "the record out-scores. Want / have = Discogs users who want it / own it. "
        "The attached spreadsheet has Keep? and Notes columns.</p></div>"
    )
    msg.add_alternative(body, subtype="html")
    if attachment is not None and attachment.is_file():
        msg.add_attachment(attachment.read_bytes(), maintype=_XLSX_TYPE[0], subtype=_XLSX_TYPE[1],
                           filename=attachment.name)
    return msg


def build_failure_email(log_path: Path, settings: EmailSettings, *, lines: int = 40) -> EmailMessage:
    """A short email with the end of the log, for a run that failed."""
    tail = log_path.read_text(errors="replace").splitlines()[-lines:] if log_path.is_file() else []
    msg = EmailMessage()
    msg["Subject"] = f"Discogs: weekly run failed — {date.today():%a %d %b}"
    msg["From"], msg["To"] = settings.sender, settings.recipient
    msg.set_content(f"The weekly run didn't finish. Full log: {log_path}\n\nLast {len(tail)} lines:\n\n"
                    + "\n".join(tail))
    return msg


def send(msg: EmailMessage, settings: EmailSettings) -> None:
    """Send via Gmail SMTP over SSL using the app password."""
    with smtplib.SMTP_SSL(_SMTP_HOST, _SMTP_PORT, context=ssl.create_default_context(), timeout=60) as s:
        s.login(settings.sender, settings.password)
        s.send_message(msg)
