"""Tests for which video-lookup failures get persisted to the URL cache."""

from __future__ import annotations

import pytest

from discogs_recommender.audio.fetch import fetch_video_urls
from discogs_recommender.profile.discogs_client import (
    DiscogsClientError,
    DiscogsResourceError,
)


class _FakeClient:
    def __init__(self, outcomes: dict[int, object]) -> None:
        self.outcomes = outcomes

    def get(self, url: str, *, what: str) -> dict:
        outcome = self.outcomes[int(url.rsplit("/", 1)[1])]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_only_permanent_failures_are_recorded_as_no_videos() -> None:
    client = _FakeClient(
        {
            1: {"videos": [{"uri": "https://www.youtube.com/watch?v=a"}]},
            2: DiscogsResourceError("HTTP 500"),
            3: DiscogsClientError(404, "release_3"),
            4: RuntimeError("Failed to fetch after 7 retries"),
        }
    )

    result = fetch_video_urls([1, 2, 3, 4], client)  # type: ignore[arg-type]

    assert result == {1: ["https://www.youtube.com/watch?v=a"], 2: [], 3: []}
    # 4 is absent, so fetch_and_download treats it as missing and retries it.


@pytest.mark.parametrize("status", [401, 403])
def test_auth_failure_aborts(status: int) -> None:
    client = _FakeClient({1: DiscogsClientError(status, "release_1")})

    with pytest.raises(DiscogsClientError):
        fetch_video_urls([1], client)  # type: ignore[arg-type]


# ── yt-dlp: error reporting, auto-update, fail-fast ──────────────────────────

import os
import subprocess
import time
from pathlib import Path

import discogs_recommender.audio.fetch as fetch_module


def test_error_line_skips_the_version_warning() -> None:
    stderr = (
        b"WARNING: Your yt-dlp version (2026.08.19) is older than 90 days!\n"
        b"         It is strongly recommended to always use the latest version.\n"
        b"WARNING: [youtube] n challenge solving failed\n"
        b"ERROR: [youtube] _xleBl-yPSo: The page needs to be reloaded.\n"
    )
    assert fetch_module._ytdlp_error(stderr) == (
        "ERROR: [youtube] _xleBl-yPSo: The page needs to be reloaded."
    )
    assert fetch_module._ytdlp_error(b"just a warning\n") == "just a warning"
    assert fetch_module._ytdlp_error(b"") == "(no output)"


@pytest.fixture
def pip_calls(monkeypatch: pytest.MonkeyPatch) -> list:
    """Record pip invocations instead of running them."""
    calls: list = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="2026.11.23\n", stderr="")

    monkeypatch.setattr(fetch_module.subprocess, "run", fake_run)
    monkeypatch.setattr(fetch_module, "_in_virtualenv", lambda: True)
    return calls


def _pip_installs(calls: list) -> list:
    return [c for c in calls if "pip" in c]


def test_update_runs_when_never_done(tmp_path: Path, pip_calls: list) -> None:
    fetch_module.ensure_latest_ytdlp(tmp_path)
    installs = _pip_installs(pip_calls)
    assert len(installs) == 1 and "yt-dlp[default]" in installs[0]
    assert (tmp_path / fetch_module._UPDATE_STAMP).is_file()


def test_update_skipped_within_a_day(tmp_path: Path, pip_calls: list) -> None:
    (tmp_path / fetch_module._UPDATE_STAMP).touch()
    fetch_module.ensure_latest_ytdlp(tmp_path)
    assert _pip_installs(pip_calls) == []


def test_update_runs_again_after_a_day(tmp_path: Path, pip_calls: list) -> None:
    stamp = tmp_path / fetch_module._UPDATE_STAMP
    stamp.touch()
    old = time.time() - 25 * 3600
    os.utime(stamp, (old, old))
    fetch_module.ensure_latest_ytdlp(tmp_path)
    assert len(_pip_installs(pip_calls)) == 1


def test_update_never_touches_a_system_python(
    tmp_path: Path, pip_calls: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fetch_module, "_in_virtualenv", lambda: False)
    fetch_module.ensure_latest_ytdlp(tmp_path)
    assert _pip_installs(pip_calls) == []


def test_failed_update_is_not_fatal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_run(cmd, **kwargs):
        if "pip" in cmd:
            raise subprocess.CalledProcessError(1, cmd, stderr="network unreachable")
        return subprocess.CompletedProcess(cmd, 0, stdout="2026.08.19\n", stderr="")

    monkeypatch.setattr(fetch_module.subprocess, "run", failing_run)
    monkeypatch.setattr(fetch_module, "_in_virtualenv", lambda: True)
    fetch_module.ensure_latest_ytdlp(tmp_path)  # must not raise
    assert not (tmp_path / fetch_module._UPDATE_STAMP).exists()  # retried next run


def _fetch_config(tmp_path: Path):
    from test_audio_rank import _minimal_config

    config = _minimal_config(tmp_path)
    config.audio.auto_update_ytdlp = False
    config.audio.cache_audio = False
    return config


def test_systematic_download_failure_stops_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _fetch_config(tmp_path)
    urls = {rid: [f"https://youtu.be/{rid}"] for rid in range(1, 41)}
    monkeypatch.setattr(fetch_module, "fetch_video_urls", lambda ids, client, n: urls)
    monkeypatch.setattr(
        fetch_module,
        "download_audio",
        lambda *a, **k: (None, "ERROR: The page needs to be reloaded.", False),
    )
    with pytest.raises(RuntimeError, match="page needs to be reloaded"):
        fetch_module.fetch_and_download(list(urls), config, client=object())


def test_partial_failures_do_not_stop_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _fetch_config(tmp_path)
    urls = {rid: [f"https://youtu.be/{rid}"] for rid in range(1, 41)}
    monkeypatch.setattr(fetch_module, "fetch_video_urls", lambda ids, client, n: urls)

    def every_third_fails(rid, url, audio_dir, **kwargs):
        if rid % 3 == 0:
            return None, "ERROR: Video unavailable", False
        return tmp_path / f"{rid}.wav", None, False

    monkeypatch.setattr(fetch_module, "download_audio", every_third_fails)
    audio_paths, _ = fetch_module.fetch_and_download(list(urls), config, client=object())
    assert len(audio_paths) == 27  # 40 minus the 13 multiples of 3


def test_error_summary_groups_by_kind_not_video() -> None:
    a = fetch_module._error_kind("ERROR: [youtube] kW__1uBT4ug: Video unavailable. This video is private")
    b = fetch_module._error_kind("ERROR: [youtube] s9sEKXqn9vs: Video unavailable. This video is private")
    assert a == b == "ERROR: [youtube] Video unavailable. This video is private"


def test_downloads_are_capped_per_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _fetch_config(tmp_path)
    config.audio.max_videos_per_release = 3
    urls = {1: [f"https://youtu.be/{i}" for i in range(6)]}  # an old cache entry with 6
    monkeypatch.setattr(fetch_module, "fetch_video_urls", lambda ids, client, n: urls)
    seen: list = []

    def fake_download(rid, url, audio_dir, **kwargs):
        seen.append(url)
        return tmp_path / f"{rid}_{len(seen)}.wav", None, False

    monkeypatch.setattr(fetch_module, "download_audio", fake_download)
    fetch_module.fetch_and_download([1], config, client=object())
    assert len(seen) == 3
