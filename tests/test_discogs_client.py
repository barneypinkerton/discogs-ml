"""Tests for DiscogsClient retry/pagination behaviour."""

from __future__ import annotations

import pytest

from discogs_recommender.config import DiscogsApiConfig
from discogs_recommender.profile.discogs_client import DiscogsClient
import discogs_recommender.profile.discogs_client as discogs_client_module


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None) -> None:
        self.status_code = status_code
        self._payload = payload or {}

    def json(self) -> dict:
        return self._payload

    def raise_for_status(self) -> None:
        pass


def _client(monkeypatch: pytest.MonkeyPatch) -> DiscogsClient:
    monkeypatch.setattr(discogs_client_module.time, "sleep", lambda _s: None)
    return DiscogsClient(DiscogsApiConfig(user_token="x", username="y"))


def test_paginate_stops_without_crashing_on_http_500(monkeypatch: pytest.MonkeyPatch) -> None:
    """A broken resource (HTTP 500) on any page must stop pagination, not

    abort with an uncaught exception and lose everything fetched so far.
    """
    client = _client(monkeypatch)
    calls = {"n": 0}

    def fake_get(*_args, **_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return _FakeResponse(
                200,
                {"releases": [{"id": 1}], "pagination": {"pages": 3}},
            )
        return _FakeResponse(500)

    monkeypatch.setattr(discogs_client_module.requests, "get", fake_get)

    rows = client.paginate("https://api.discogs.com/fake", "releases", what="test")

    assert rows == [{"id": 1}]
    assert calls["n"] == 2
    assert client.last_paginate_truncated is True


def test_get_retries_then_succeeds_on_transient_error(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(monkeypatch)
    calls = {"n": 0}

    def fake_get(*_args, **_kwargs):
        calls["n"] += 1
        if calls["n"] < 2:
            return _FakeResponse(503)
        return _FakeResponse(200, {"ok": True})

    monkeypatch.setattr(discogs_client_module.requests, "get", fake_get)

    data = client.get("https://api.discogs.com/fake", what="test")

    assert data == {"ok": True}
    assert calls["n"] == 2


@pytest.mark.parametrize("status", [401, 403, 404])
def test_get_does_not_retry_client_errors(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    """A bad token or missing resource fails fast instead of burning ~3 min of backoff."""
    client = _client(monkeypatch)
    calls = {"n": 0}

    def fake_get(*_args, **_kwargs):
        calls["n"] += 1
        return _FakeResponse(status)

    monkeypatch.setattr(discogs_client_module.requests, "get", fake_get)

    with pytest.raises(discogs_client_module.DiscogsClientError) as exc_info:
        client.get("https://api.discogs.com/fake", what="test")

    assert exc_info.value.status_code == status
    assert calls["n"] == 1


def test_response_cache_dedupes_parameterless_gets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(discogs_client_module.time, "sleep", lambda _s: None)
    client = DiscogsClient(DiscogsApiConfig(user_token="x", username="y"), cache_responses=True)
    calls = {"n": 0}

    def fake_get(*_args, **_kwargs):
        calls["n"] += 1
        return _FakeResponse(200, {"id": 1})

    monkeypatch.setattr(discogs_client_module.requests, "get", fake_get)

    client.get("https://api.discogs.com/releases/1")
    client.get("https://api.discogs.com/releases/1")
    assert calls["n"] == 1
    # Paginated (parameterised) requests are never cached.
    client.get("https://api.discogs.com/x", {"page": 1})
    client.get("https://api.discogs.com/x", {"page": 1})
    assert calls["n"] == 3


def test_response_cache_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(monkeypatch)
    calls = {"n": 0}

    def fake_get(*_args, **_kwargs):
        calls["n"] += 1
        return _FakeResponse(200, {})

    monkeypatch.setattr(discogs_client_module.requests, "get", fake_get)

    client.get("https://api.discogs.com/releases/1")
    client.get("https://api.discogs.com/releases/1")
    assert calls["n"] == 2
