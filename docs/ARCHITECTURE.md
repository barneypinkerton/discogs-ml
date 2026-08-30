# Architecture

## Data flow

```text
Discogs API → profile/releases.json
Discogs dumps → discogs-xml2db (vendored ETL, not in-repo) → CSV → SQLite
profile + SQLite → exports/candidates.csv → exports/recommendations.csv
recommendations.csv + local MP3 collection embeddings → exports/top10/top10_vN.csv
```

## Pipeline stages

`pipeline.py` defines `STAGES` in this order; `run_stage`/`run_through` execute them via `cli.py`.

| Stage | Module | Output | Status |
|-------|--------|--------|--------|
| `build_labels` | `catalog/label_graph.py` | `catalog/label_data.json`, `catalog/label_family.json` | Done |
| `sync_profile` | `profile/sync.py` | `profile/releases.json` | Done |
| `discover` | `recommend/discover.py` | `exports/candidates.csv` | Done |
| `score` | `recommend/score.py` | `exports/recommendations.csv` | Done |
| `audio_rank` | `audio/fetch.py`, `audio/embed.py`, `audio/rank.py` | `exports/top10/top10_vN.csv` (versioned, one file per run) | Done |

The Discogs dump → SQLite ETL (`export_csv` / `load_sqlite`) is not implemented in this repo — it's handled by the vendored `vendor/discogs-xml2db` tool, run separately per the dump-import instructions in that submodule.

The one-time collection taste profile (`my_collection_embeddings.npz`, built from a local MP3/WAV/FLAC folder via `scripts/build_collection_profile.py`) is a prerequisite for `audio_rank` but is not itself a pipeline stage.

## Run full pipeline

```bash
source .venv/bin/activate
cp .env.example .env   # set DISCOGS_USER_TOKEN, DISCOGS_USERNAME
python main.py --through score
python main.py audio_rank   # requires my_collection_embeddings.npz — see README "Step 0"
```

Outputs:

- `~/DiscogsData/profile/releases.json`
- `~/DiscogsData/exports/candidates.csv`
- `~/DiscogsData/exports/recommendations.csv`
- `~/DiscogsData/exports/top10/top10_vN.csv`

## Archive reference

- Label graph: v12 `02.2_database_setup with label family creation.ipynb`
- SQL discovery: v12 `03.3_candidate_scoring.ipynb`
- API profile: v11 `discogs_ml_v11.ipynb`
- Scoring formula: v11 `discogs_ml_v11.ipynb` (have/want + overknown penalty)
