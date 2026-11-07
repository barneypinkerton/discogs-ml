"""Tests for wizard input parsing and which stages trigger the wizard."""

from __future__ import annotations

import pytest

import discogs_recommender.cli as cli
from discogs_recommender.ui.preferences import UserPreferences
from discogs_recommender.ui.wizard import parse_year_range


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1993-2005", (1993, 2005)),
        (" 1993 - 2005 ", (1993, 2005)),
        ("1999", (1999, 1999)),
        ("2005-1993", (1993, 2005)),
        ("", None),
        ("nineties", None),
        ("1990-", None),
    ],
)
def test_parse_year_range(text: str, expected: tuple[int, int] | None) -> None:
    assert parse_year_range(text) == expected


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> dict:
    calls: dict = {"wizard": [], "stages": []}
    monkeypatch.setattr(cli, "load_config", lambda _path: object())

    def fake_wizard(config, *, ask_prefs, ask_vibe):
        calls["wizard"].append({"ask_prefs": ask_prefs, "ask_vibe": ask_vibe})
        return UserPreferences(preferred_countries=["Italy"])

    monkeypatch.setattr(cli, "_run_wizard", fake_wizard)
    monkeypatch.setattr(
        cli,
        "run_stage",
        lambda name, config, *, force, user_prefs: calls["stages"].append((name, force)),
    )
    return calls


def test_score_alone_never_asks_for_preferences(recorded: dict) -> None:
    cli.main(["score", "--interactive"])
    assert recorded["wizard"] == []
    assert recorded["stages"] == [("score", False)]


def test_discover_asks_for_preferences_and_forces_score(recorded: dict) -> None:
    cli.main(["--through", "score", "--interactive"])
    assert recorded["wizard"] == [{"ask_prefs": True, "ask_vibe": False}]
    assert recorded["stages"] == [
        ("sync_profile", False),
        ("discover", True),
        ("score", True),
    ]
