"""Compute Essentia EffNet embeddings from audio files."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".aiff", ".aif", ".m4a"}


def _load_essentia_model(model_path: Path):
    try:
        import essentia.standard as es  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(
            "essentia-tensorflow is required for audio embeddings. "
            "Install it with: pip install -r requirements-audio.txt"
        ) from exc

    if not model_path.is_file():
        raise FileNotFoundError(
            f"EffNet model not found at {model_path}. "
            "Download the Discogs EffNet model from https://essentia.upf.edu/models.html "
            "and place it at that path."
        )

    return es.TensorflowPredictEffnetDiscogs(
        graphFilename=str(model_path),
        output="PartitionedCall:1",
    )


_SAMPLE_RATE = 16000


def excerpt_slices(
    audio: np.ndarray,
    centres: Sequence[float] | None,
    seconds: float | None,
    sample_rate: int = _SAMPLE_RATE,
) -> np.ndarray:
    """Slices of *seconds* centred at each fraction in *centres*, joined into one clip.

    Several slices spread through a track (e.g. 20/50/80%) capture more of it
    than one from the middle, which can land on a breakdown or a build-up:
    measured against full-track scores on 100 releases, 3x20 s gave rank
    agreement 0.990 vs 0.953 for one middle 30 s slice. They're joined so the
    model runs once — EffNet-Discogs (bs64) costs about the same per call up
    to ~64 s of audio, so 3 separate calls would triple the cost while the
    joins themselves made no measurable difference.
    Returns all of *audio* if *seconds* is unset or the track is too short to
    hold the slices without overlapping.
    """
    if not seconds or not centres:
        return audio
    n = int(seconds * sample_rate)
    if len(audio) <= n * len(centres):
        return audio
    parts = []
    for c in centres:
        start = min(max(int(len(audio) * c) - n // 2, 0), len(audio) - n)
        parts.append(audio[start : start + n])
    return np.concatenate(parts)


def embed_audio_file(
    audio_path: Path,
    model,
    slice_centres: Sequence[float] | None = None,
    slice_s: float | None = None,
) -> np.ndarray | None:
    """Return mean-pooled EffNet embedding for *audio_path*, or None on error.

    The mean pool is over the temporal frames produced by the EffNet model for
    a single audio file. With *slice_centres* and *slice_s*, only those slices
    are embedded (fast screening; see excerpt_slices and audio.rank).
    """
    try:
        import essentia.standard as es  # type: ignore[import]

        loader = es.MonoLoader(
            filename=str(audio_path),
            sampleRate=_SAMPLE_RATE,
            resampleQuality=4,
        )
        audio = excerpt_slices(loader(), slice_centres, slice_s)
        if len(audio) == 0:
            logger.warning("Empty audio loaded from %s", audio_path)
            return None

        embeddings = model(audio)
        if embeddings is None or len(embeddings) == 0:
            logger.warning("No embeddings produced for %s", audio_path)
            return None

        return np.mean(embeddings, axis=0).astype(np.float32)

    except Exception as exc:
        logger.warning("Embedding failed for %s: %s", audio_path, exc)
        return None


def compute_candidate_embeddings(
    audio_paths: dict[int, list[Path]],
    model_path: Path,
    *,
    slice_centres: Sequence[float] | None = None,
    slice_s: float | None = None,
) -> dict[int, np.ndarray]:
    """Embed every downloaded track of each release, keeping tracks separate.

    Returns release_id → (n_tracks, dim) float32 array, one row per track that
    embedded successfully. Tracks are deliberately NOT averaged into one
    vector here: averaging smooths out what's distinctive about each track and
    pulls the result towards the centre of any taste profile, so a release
    with six tracks on YouTube would outscore a one-track release that sounds
    just as close. Scoring is done per track instead (see audio.rank).
    """
    if not audio_paths:
        return {}

    model = _load_essentia_model(model_path)
    results: dict[int, np.ndarray] = {}
    releases_done = 0

    for rid, paths in audio_paths.items():
        track_embeddings: list[np.ndarray] = []
        for path in paths:
            emb = embed_audio_file(path, model, slice_centres, slice_s)
            if emb is not None:
                track_embeddings.append(emb)

        if track_embeddings:
            results[rid] = np.stack(track_embeddings).astype(np.float32)
            logger.debug(
                "Release %s: %s / %s tracks embedded successfully",
                rid,
                len(track_embeddings),
                len(paths),
            )

        releases_done += 1
        if releases_done % 10 == 0:
            logger.info("Embedded: %s / %s releases", releases_done, len(audio_paths))

    logger.info(
        "Embeddings computed: %s / %s releases",
        len(results),
        len(audio_paths),
    )
    return results


# Bumped when the cache layout changes. v1 stored one averaged vector per
# release, which can't be split back into tracks, so a v1 cache is discarded
# and rebuilt (from the downloaded audio, so no re-download is needed).
_CACHE_FORMAT = "per_track_v2"


def load_embedding_cache(cache_path: Path) -> dict[int, np.ndarray]:
    """Load cached per-track candidate embeddings keyed by release_id.

    Returns release_id → (n_tracks, dim) array, or an empty dict if the cache
    doesn't exist yet or is in an older layout.
    """
    if not cache_path.is_file():
        return {}
    try:
        data = np.load(cache_path)
        if "format" not in data or str(data["format"]) != _CACHE_FORMAT:
            logger.info(
                "Embedding cache %s is in an older one-vector-per-release format; "
                "re-embedding from the downloaded audio",
                cache_path,
            )
            return {}
        ids = data["release_ids"]
        embs = data["embeddings"]
        out: dict[int, np.ndarray] = {}
        for rid in np.unique(ids):
            out[int(rid)] = embs[ids == rid]
        return out
    except Exception as exc:
        logger.warning("Could not load embedding cache %s: %s — starting fresh", cache_path, exc)
        return {}


def save_embedding_cache(cache_path: Path, embeddings: dict[int, np.ndarray]) -> None:
    """Write per-track embeddings to *cache_path* as an NPZ file.

    Stored flat: one row per track, with release_ids repeated per row.
    """
    if not embeddings:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ids = np.concatenate(
        [np.full(len(tracks), rid, dtype=np.int64) for rid, tracks in embeddings.items()]
    )
    embs = np.concatenate([np.atleast_2d(t) for t in embeddings.values()]).astype(np.float32)
    np.savez(cache_path, format=np.array(_CACHE_FORMAT), release_ids=ids, embeddings=embs)
    logger.debug(
        "Saved embedding cache: %s releases, %s tracks → %s",
        len(embeddings), len(ids), cache_path,
    )


def build_vibe_profile(
    music_dir: Path,
    model_path: Path,
    save_path: Path,
    *,
    force: bool = False,
) -> Path:
    """Embed every audio file in *music_dir* and save an NPZ taste profile.

    The saved file contains 'filenames', 'embeddings', and 'centroid' keys —
    the same format expected by audio_rank's _load_taste_profile.

    Prints progress directly (intended for interactive wizard use).
    """
    if save_path.exists() and not force:
        print(f"  Vibe profile already exists at {save_path} (use --force to rebuild)")
        return save_path

    audio_files = sorted(
        p for p in music_dir.rglob("*") if p.suffix.lower() in AUDIO_EXTENSIONS
    )
    if not audio_files:
        raise ValueError(f"No audio files found in {music_dir}")

    print(f"  Found {len(audio_files)} audio file(s) — loading EffNet model …")
    model = _load_essentia_model(model_path)

    filenames: list[str] = []
    embeddings: list[np.ndarray] = []

    for i, path in enumerate(audio_files, 1):
        emb = embed_audio_file(path, model)
        if emb is not None:
            filenames.append(path.name)
            embeddings.append(emb)
            print(f"  [{i}/{len(audio_files)}] {path.name}")
        else:
            print(f"  [{i}/{len(audio_files)}] SKIP {path.name}")

    if not embeddings:
        raise RuntimeError("No tracks could be embedded — check audio files and model.")

    emb_matrix = np.array(embeddings, dtype=np.float32)
    centroid = emb_matrix.mean(axis=0, keepdims=True)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(save_path, filenames=filenames, embeddings=emb_matrix, centroid=centroid)

    print(f"\n  Embedded {len(embeddings)}/{len(audio_files)} tracks")
    print(f"  Saved vibe profile → {save_path}")

    try:
        from sklearn.metrics.pairwise import cosine_similarity as cos_sim  # type: ignore[import]
        sims = cos_sim(emb_matrix, centroid).ravel()
        ranked = sorted(zip(filenames, sims), key=lambda x: x[1], reverse=True)
        print("  Most representative:")
        for name, sim in ranked[:3]:
            print(f"    {sim:.4f}  {name}")
    except ImportError:
        pass

    return save_path
