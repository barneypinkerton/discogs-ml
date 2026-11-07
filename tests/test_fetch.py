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
