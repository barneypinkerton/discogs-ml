"""Discogs REST API client with rate limiting and retries."""

from __future__ import annotations

import logging
import random
import time
from json import JSONDecodeError
from typing import Any

import requests

from discogs_recommender.config import DiscogsApiConfig

logger = logging.getLogger(__name__)


class DiscogsResourceError(RuntimeError):
    """A single Discogs resource is permanently broken (e.g. HTTP 500).

    Retrying will not help. Callers that fetch one item at a time should catch
    this and skip the item; :meth:`DiscogsClient.paginate` catches it itself
    and stops pagination rather than losing everything fetched so far.
    """


class DiscogsClientError(RuntimeError):
    """A 4xx response other than 429 (bad token, private collection, missing
    release). The request itself is wrong, so retrying can't fix it.
    """

    def __init__(self, status_code: int, what: str) -> None:
        super().__init__(f"HTTP {status_code} for {what}")
        self.status_code = status_code


class DiscogsClient:
    def __init__(self, config: DiscogsApiConfig, *, cache_responses: bool = False) -> None:
        """*cache_responses* memoises successful parameterless GETs for this
        client's lifetime, so one run never fetches the same release twice.
        Off by default: paginated or long-lived callers want fresh data.
        """
        if not config.user_token or not config.username:
            raise ValueError(
                "DISCOGS_USER_TOKEN and DISCOGS_USERNAME must be set in .env"
            )
        self.config = config
        self.last_paginate_truncated = False
        self._cache: dict[str, dict] | None = {} if cache_responses else None
        self._sleep_s = 60.0 / max(config.requests_per_min, 1)
        self._ua = (
            f"DiscogsRecommender/0.1 (+https://www.discogs.com/user/{config.username})"
        )

    def _headers(self) -> dict[str, str]:
        return {
            "User-Agent": self._ua,
            "Authorization": f"Discogs token={self.config.user_token}",
            "Accept": "application/json",
            "Connection": "keep-alive",
        }

    def _backoff(self, attempt: int) -> float:
        cap = 120.0
        base = self._sleep_s
        return min(cap, base * (1.9 ** (attempt - 1))) + random.uniform(0, 0.9)

    def get(self, url: str, params: dict[str, Any] | None = None, *, what: str = "api") -> dict:
        use_cache = self._cache is not None and not params
        if use_cache and url in self._cache:
            return self._cache[url]
        data = self._get_uncached(url, params or {}, what=what)
        if use_cache:
            self._cache[url] = data
        return data

    def _get_uncached(self, url: str, params: dict[str, Any], *, what: str) -> dict:
        for attempt in range(1, self.config.max_retries + 1):
            try:
                time.sleep(self._sleep_s)
                response = requests.get(
                    url,
                    headers=self._headers(),
                    params=params,
                    timeout=self.config.timeout_s,
                )
                if response.status_code == 500:
                    # 500 = broken resource on Discogs' side — retrying won't help
                    raise DiscogsResourceError(f"HTTP 500 for {what} — skipping")
                if response.status_code in (429, 502, 503, 504):
                    sleep_for = self._backoff(attempt)
                    logger.warning(
                        "[%s retry %s] HTTP %s; sleep %.1fs",
                        what,
                        attempt,
                        response.status_code,
                        sleep_for,
                    )
                    time.sleep(sleep_for)
                    continue
                if 400 <= response.status_code < 500:
                    # Raised outside the except below, so it is never retried.
                    raise DiscogsClientError(response.status_code, what)
                response.raise_for_status()
                return response.json()
            except (requests.RequestException, JSONDecodeError) as exc:
                sleep_for = self._backoff(attempt)
                logger.warning(
                    "[%s retry %s] %s; sleep %.1fs",
                    what,
                    attempt,
                    type(exc).__name__,
                    sleep_for,
                )
                time.sleep(sleep_for)
        raise RuntimeError(f"Failed to fetch {what} after {self.config.max_retries} retries")

    def paginate(
        self,
        url: str,
        result_key: str,
        *,
        what: str,
        per_page: int | None = None,
    ) -> list[dict]:
        per_page = per_page or self.config.per_page
        page = 1
        rows: list[dict] = []
        self.last_paginate_truncated = False
        while True:
            try:
                data = self.get(url, {"page": page, "per_page": per_page}, what=what)
            except DiscogsResourceError as exc:
                logger.warning(
                    "Stopping pagination for %s at page %s: %s — result is incomplete",
                    what, page, exc,
                )
                self.last_paginate_truncated = True
                break
            rows.extend(data.get(result_key, []))
            pagination = data.get("pagination") or {}
            if page >= pagination.get("pages", 1):
                break
            page += 1
        return rows
