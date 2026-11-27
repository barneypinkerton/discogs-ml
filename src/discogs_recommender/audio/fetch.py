"""Fetch video URLs from Discogs API and download audio via yt-dlp."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from discogs_recommender.config import AppConfig
from discogs_recommender.profile.discogs_client import (
    DiscogsClient,
    DiscogsClientError,
    DiscogsResourceError,
)

logger = logging.getLogger(__name__)

# yt-dlp always runs from this project's own environment, the one
# ensure_latest_ytdlp() keeps current. Picking up a Homebrew/system copy
# instead meant a stale extractor nobody was updating: YouTube changes its
# bot checks every few weeks, and a 3-month-old yt-dlp failed every download.
_YTDLP_CMD = [sys.executable, "-m", "yt_dlp"]

# "[default]" pulls in yt-dlp-ejs, the script that solves YouTube's
# JavaScript challenge (it also needs a JS runtime such as Deno on PATH).
_YTDLP_PACKAGE = "yt-dlp[default]"
_UPDATE_STAMP = ".yt_dlp_last_update"
_UPDATE_INTERVAL_S = 24 * 3600

# If this many fresh downloads in a row fail before any succeeds, the problem
# is systemic (stale yt-dlp, missing JS runtime, bad cookies), so stop rather
# than spend the whole run failing and write a near-empty list.
_FAIL_FAST_AFTER = 20


def _in_virtualenv() -> bool:
    return sys.prefix != sys.base_prefix


def _ytdlp_version() -> str:
    try:
        out = subprocess.run(
            [*_YTDLP_CMD, "--version"], capture_output=True, text=True, timeout=30
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "not installed"


def ensure_latest_ytdlp(stamp_dir: Path, *, force: bool = False) -> None:
    """Upgrade yt-dlp (with its challenge solver) at most once a day.

    Only inside a virtualenv, so it never modifies a system Python. Failure
    (e.g. offline) is logged and the run continues with what's installed.
    """
    stamp = stamp_dir / _UPDATE_STAMP
    if not force and stamp.is_file() and time.time() - stamp.stat().st_mtime < _UPDATE_INTERVAL_S:
        logger.info("yt-dlp %s (update check done within the last day)", _ytdlp_version())
        return
    if not _in_virtualenv():
        logger.warning(
            "Not running in a virtualenv, so not auto-updating yt-dlp (%s). "
            "Update it yourself: %s -m pip install --upgrade '%s'",
            _ytdlp_version(), sys.executable, _YTDLP_PACKAGE,
        )
        return
    before = _ytdlp_version()
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--upgrade", "--quiet", _YTDLP_PACKAGE],
            check=True, capture_output=True, text=True, timeout=300,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        logger.warning(
            "Could not update yt-dlp (staying on %s): %s", before, detail.strip()[-300:]
        )
        return
    stamp_dir.mkdir(parents=True, exist_ok=True)
    stamp.touch()
    after = _ytdlp_version()
    if after != before:
        logger.info("Updated yt-dlp %s → %s", before, after)
    else:
        logger.info("yt-dlp %s is the latest", after)


def _error_kind(error: str) -> str:
    """Drop the video id so identical failures group in the summary."""
    return re.sub(r"\[(\w+)\] [\w-]+: ", r"[\1] ", error)


def _ytdlp_error(stderr: bytes | str) -> str:
    """The line that explains a yt-dlp failure: its last ERROR line.

    yt-dlp prints warnings first (e.g. "your version is older than 90 days"),
    so the head of stderr is usually a warning, not the cause.
    """
    text = stderr.decode(errors="replace") if isinstance(stderr, bytes) else stderr
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    errors = [l for l in lines if l.startswith("ERROR:")]
    return (errors or lines or ["(no output)"])[-1][:300]


def _get_video_urls(release_data: dict[str, Any]) -> list[str]:
    """Return all YouTube URLs from a release's videos list."""
    return [
        video["uri"]
        for video in (release_data.get("videos") or [])
        if "youtube.com" in video.get("uri", "") or "youtu.be" in video.get("uri", "")
    ]


def fetch_video_urls(
    release_ids: list[int],
    client: DiscogsClient,
    max_per_release: int = 6,
) -> dict[int, list[str]]:
    """Return all YouTube URLs for each release_id (capped at max_per_release).

    The result is persisted to the URL cache, so only *permanent* failures
    (HTTP 500 broken resource, 404 missing release) are recorded as "no
    videos". Transient failures are left out so the next run retries them,
    and auth failures (401/403) abort, since every later lookup would fail too.
    """
    result: dict[int, list[str]] = {}
    for i, rid in enumerate(release_ids):
        try:
            data = client.get(
                f"https://api.discogs.com/releases/{rid}",
                what=f"release_{rid}",
            )
            result[rid] = _get_video_urls(data)[:max_per_release]
        except DiscogsClientError as exc:
            if exc.status_code in (401, 403):
                raise
            logger.warning("release %s video lookup failed: %s", rid, exc)
            if exc.status_code == 404:
                result[rid] = []
        except DiscogsResourceError as exc:
            logger.warning("release %s video lookup failed: %s", rid, exc)
            result[rid] = []
        except Exception as exc:
            logger.warning(
                "release %s video lookup failed (will retry next run): %s", rid, exc
            )
        if (i + 1) % 10 == 0:
            logger.info("Fetched video URLs: %s / %s", i + 1, len(release_ids))
    return result


def download_audio(
    release_id: int,
    url: str,
    audio_dir: Path,
    *,
    track_idx: int = 0,
    timeout_s: int = 120,
    cache: bool = True,
    cookies_from_browser: str = "",
) -> tuple[Path | None, str | None, bool]:
    """Download full audio for *url* to *audio_dir*/{release_id}_t{track_idx}.wav.

    Returns ``(path, error, from_cache)``: *path* is None on failure, with
    *error* the line explaining why.

    *cookies_from_browser* (e.g. "chrome", "safari") is passed straight to
    yt-dlp's `--cookies-from-browser` so it authenticates using that
    browser's real, logged-in YouTube session. YouTube now blocks most
    anonymous requests outright ("Sign in to confirm you're not a bot"), so
    this is required for reliable downloads, not just an optimization.
    """
    audio_dir.mkdir(parents=True, exist_ok=True)
    out_path = audio_dir / f"{release_id}_t{track_idx}.wav"

    if cache and out_path.exists():
        logger.debug("Audio cache hit: %s", out_path)
        return out_path, None, True

    cmd = [
        *_YTDLP_CMD,
        "--no-update",  # updates are handled by ensure_latest_ytdlp()
        "--no-playlist",
        "--extract-audio",
        "--audio-format", "wav",
        "--audio-quality", "0",
        "--postprocessor-args", "ffmpeg:-ar 16000 -ac 1",
        "-o", str(out_path),
        "--quiet",
    ]
    if cookies_from_browser:
        cmd += ["--cookies-from-browser", cookies_from_browser]
    cmd.append(url)
    try:
        subprocess.run(cmd, check=True, timeout=timeout_s, capture_output=True)
        if out_path.exists():
            return out_path, None, False
        error = "yt-dlp exited cleanly but wrote no file"
    except subprocess.TimeoutExpired:
        error = f"timed out after {timeout_s}s"
    except subprocess.CalledProcessError as exc:
        error = _ytdlp_error(exc.stderr or b"")
    logger.warning("yt-dlp failed for release %s track %s: %s", release_id, track_idx, error)
    return None, error, False


def delete_audio(audio_paths: dict[int, list[Path]]) -> int:
    """Delete downloaded audio once it's embedded; returns bytes freed.

    Only the embeddings are re-used, and full 16 kHz WAVs are ~13 MB each:
    keeping them grew candidate_audio/ to 24 GB.
    """
    freed = 0
    for paths in audio_paths.values():
        for path in paths:
            try:
                freed += path.stat().st_size
                path.unlink()
            except FileNotFoundError:
                continue
    return freed


def fetch_and_download(
    release_ids: list[int],
    config: AppConfig,
    client: DiscogsClient | None = None,
) -> tuple[dict[int, list[Path]], dict[int, list[str]]]:
    """Fetch video URLs (cached) then download all tracks in parallel.

    Pass a shared *client* so later lookups of the same releases reuse its
    response cache.

    Returns:
        audio_paths — release_id → list of local wav paths (one per track)
        url_map     — release_id → list of YouTube URLs (for linking in the UI)
    """
    client = client or DiscogsClient(config.discogs)
    audio_cfg = config.audio
    audio_dir = config.paths.candidate_audio_dir
    audio_dir.mkdir(parents=True, exist_ok=True)
    if audio_cfg.auto_update_ytdlp:
        ensure_latest_ytdlp(audio_dir)

    # ── URL cache ──────────────────────────────────────────────────────────
    url_cache_file = audio_dir / "url_cache.json"
    url_map: dict[int, list[str]] = {}

    if audio_cfg.cache_audio and url_cache_file.exists():
        try:
            raw = json.loads(url_cache_file.read_text())
            url_map = {int(k): v for k, v in raw.items()}
        except Exception:
            url_map = {}

    missing = [rid for rid in release_ids if rid not in url_map]
    if missing:
        logger.info("Fetching video URLs for %s releases …", len(missing))
        new_urls = fetch_video_urls(missing, client, audio_cfg.max_videos_per_release)
        url_map.update(new_urls)
        try:
            url_cache_file.write_text(json.dumps({str(k): v for k, v in url_map.items()}))
        except Exception as exc:
            logger.warning("Could not write URL cache: %s", exc)
    else:
        logger.info("Video URLs loaded from cache for all %s releases", len(release_ids))

    # The URL cache may hold more videos per release than we now download
    # (older runs fetched up to 6), so cap here as well as at lookup time.
    per_release = audio_cfg.max_videos_per_release
    total_urls = sum(len(url_map.get(rid, [])[:per_release]) for rid in release_ids)
    releases_with_video = sum(1 for rid in release_ids if url_map.get(rid))
    logger.info(
        "Video URLs: %s tracks across %s / %s releases — downloading with %s workers …",
        total_urls, releases_with_video, len(release_ids), audio_cfg.download_workers,
    )

    # ── Parallel downloads ─────────────────────────────────────────────────
    audio_dict: dict[int, dict[int, Path]] = defaultdict(dict)
    tracks_attempted = 0
    fresh_attempts = fresh_successes = 0
    errors: Counter[str] = Counter()

    with ThreadPoolExecutor(max_workers=audio_cfg.download_workers) as executor:
        futures: dict[Any, tuple[int, int]] = {}
        for rid in release_ids:
            for i, url in enumerate(url_map.get(rid, [])[:per_release]):
                f = executor.submit(
                    download_audio, rid, url, audio_dir,
                    track_idx=i,
                    timeout_s=audio_cfg.download_timeout_s,
                    cache=audio_cfg.cache_audio,
                    cookies_from_browser=audio_cfg.cookies_from_browser,
                )
                futures[f] = (rid, i)

        for future in as_completed(futures):
            rid, track_idx = futures[future]
            tracks_attempted += 1
            try:
                path, error, from_cache = future.result()
            except Exception as exc:
                path, error, from_cache = None, f"{type(exc).__name__}: {exc}", False
                logger.warning("Release %s track %s failed: %s", rid, track_idx, exc)
            if path is not None:
                audio_dict[rid][track_idx] = path
            if not from_cache:
                fresh_attempts += 1
                fresh_successes += path is not None
                if error:
                    errors[_error_kind(error)] += 1
            if fresh_attempts >= _FAIL_FAST_AFTER and fresh_successes == 0:
                executor.shutdown(wait=False, cancel_futures=True)
                common, n = errors.most_common(1)[0]
                raise RuntimeError(
                    f"The first {fresh_attempts} audio downloads all failed, so stopping "
                    f"early. Most common error ({n}x): {common}\n"
                    f"Usually a stale yt-dlp or a missing JavaScript runtime. Try: "
                    f"{sys.executable} -m pip install --upgrade '{_YTDLP_PACKAGE}', "
                    f"and check `deno --version` works."
                )

            if tracks_attempted % 10 == 0:
                done = sum(1 for d in audio_dict.values() if d)
                logger.info(
                    "Downloading: %s / %s tracks (%s releases done)",
                    tracks_attempted, total_urls, done,
                )

    audio_paths = {
        rid: [d[i] for i in sorted(d.keys())]
        for rid, d in audio_dict.items()
        if d
    }
    total_tracks = sum(len(p) for p in audio_paths.values())
    logger.info(
        "Audio downloaded: %s tracks across %s / %s releases",
        total_tracks, len(audio_paths), len(release_ids),
    )
    if errors:
        logger.warning(
            "%s of %s new downloads failed. Most common errors: %s",
            sum(errors.values()), fresh_attempts,
            " | ".join(f"{n}x {e}" for e, n in errors.most_common(3)),
        )
    return audio_paths, url_map
