"""Build the taste profile: EffNet embeddings of a folder of tracks you choose.

Usage:
    python scripts/build_taste_profile.py --music-dir tech-embedz [--force]

Reads every .mp3/.wav/.flac/.aiff/.m4a file in the given directory, runs
Essentia EffNet on each, mean-pools frame embeddings into one vector per track,
computes a centroid across all tracks, and writes the taste profile that
audio_rank scores candidates against (config paths.taste_profile, by default
$DISCOGS_DATA_ROOT/embeddings/tech_embedz.npz).

Re-run it with --force whenever you add or remove tracks; the next weekly run
picks up the new profile. (Formerly build_collection_profile.py.)

Prerequisites:
    pip install -r requirements-audio.txt
    # Download discogs_artist_embeddings-effnet-bs64-1.pb from
    # https://essentia.upf.edu/models.html and place in $DISCOGS_DATA_ROOT/embeddings/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from discogs_recommender.config import load_config

# Same paths as the pipeline (config/default.yaml + .env), so the data root
# set in .env is honoured; reading the env var directly here missed .env.
_PATHS = load_config().paths
DEFAULT_MODEL_PATH = _PATHS.effnet_model
DEFAULT_SAVE_PATH = _PATHS.taste_profile


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build EffNet collection profile from local audio files",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--music-dir", "--mp3-dir",
        dest="mp3_dir",
        type=Path,
        required=True,
        help="Folder of tracks that define your taste (MP3/WAV/FLAC/AIFF/M4A)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to discogs_artist_embeddings-effnet-bs64-1.pb",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_SAVE_PATH,
        help="Where to write the profile (default: config paths.taste_profile)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild even if output file already exists",
    )
    args = parser.parse_args()

    mp3_dir = args.mp3_dir.expanduser().resolve()
    if not mp3_dir.is_dir():
        print(f"ERROR: --music-dir does not exist: {mp3_dir}")
        sys.exit(1)

    from discogs_recommender.audio.embed import build_vibe_profile
    try:
        build_vibe_profile(mp3_dir, args.model, args.output, force=args.force)
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
