"""Tests for wizard input parsing and which stages trigger the wizard."""

from __future__ import annotations

import pytest

import discogs_recommender.cli as cli
from types import SimpleNamespace

from discogs_recommender.config import PreferencesConfig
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
    calls["config"] = SimpleNamespace(preferences=PreferencesConfig())
    monkeypatch.setattr(cli, "load_config", lambda _path: calls["config"])

    def fake_wizard(config, *, ask_prefs, ask_vibe):
        calls["wizard"].append({"ask_prefs": ask_prefs, "ask_vibe": ask_vibe})
        return UserPreferences(preferred_countries=["Italy"])

    monkeypatch.setattr(cli, "_run_wizard", fake_wizard)
    monkeypatch.setattr(
        cli,
        "run_stage",
        lambda name, config, *, force, user_prefs: (
            calls["stages"].append((name, force)), calls.__setitem__("prefs", user_prefs)
        ),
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


def test_saved_preferences_used_for_unattended_runs(recorded: dict) -> None:
    recorded["config"].preferences = PreferencesConfig(
        styles=["UK Garage"], countries=["Spain"], year_from=1995, year_to=2008
    )
    cli.main(["--through", "score", "--no-interactive"])
    assert recorded["wizard"] == []
    prefs = recorded["prefs"]
    assert prefs.preferred_styles == ["UK Garage"] and prefs.preferred_countries == ["Spain"]
    assert (prefs.year_from, prefs.year_to) == (1995, 2008)
    # Saved picks follow normal caching: no forced rebuild.
    assert ("discover", False) in recorded["stages"]


def test_wizard_answer_beats_saved_preferences(recorded: dict) -> None:
    recorded["config"].preferences = PreferencesConfig(countries=["Spain"])
    cli.main(["--through", "score", "--interactive"])
    assert recorded["prefs"].preferred_countries == ["Italy"]  # from the fake wizard
