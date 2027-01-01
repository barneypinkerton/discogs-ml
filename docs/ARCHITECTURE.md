# Architecture

## Data flow

```text
Discogs API → profile/releases.json
Discogs dumps → discogs-xml2db (vendored ETL, not in-repo) → CSV → SQLite
profile + SQLite → exports/candidates.csv → exports/shortlist.csv
shortlist.csv + taste-profile embeddings → exports/top10/top10_vN.csv (+ review list, email)
```

## Pipeline stages

`pipeline.py` defines `STAGES` in this order and `run_stage` executes a single one; `cli.py` drives `--through`/multi-stage runs directly by looping over `STAGES`.

| Stage | Module | Output | Status |
|-------|--------|--------|--------|
| `sync_profile` | `profile/sync.py` | `profile/releases.json` | Done |
| `discover` | `recommend/discover.py` | `exports/candidates.csv` | Done |
| `select` | `recommend/select.py` | `exports/shortlist.csv` | Done |
| `audio_rank` | `audio/fetch.py`, `audio/embed.py`, `audio/rank.py` | `exports/top10/top10_vN.csv` (versioned, one file per run) | Done |

## Buckets

`discover` builds the candidate pool from up to three buckets, each with its own SQL query and its own ranking signal:

| Bucket | Source | Ranking signal |
|--------|--------|----------------|
| `affinity` | Artist/label affinity scores derived from your collection + wantlist (with label-family and cross-artist/label expansion) | `affinity_score` |
| `discovery` | Releases matching the styles present in your collection/wantlist, with no artist/label link required | `style_match_count` |
| `preference` | Wizard-supplied styles/countries/years — deliberately things your collection does *not* already point at | `preference_match_count`, full matches first (`preference_full_match_share` can reserve slots for partial matches) |

Signals are never blended into a single score. `select` fills each bucket's quota independently, sharing artist/label cap and master/work dedup state across all of them (`_CapTracker`), and backfills from other buckets if one underfills. `audio_rank` then ranks the whole pool by audio similarity with no bucket quotas.

Two ordering rules run in opposite directions and are easy to confuse:

- **Attribution** (`discover`): a release qualifying for several buckets is assigned to the *narrowest* — preference, then discovery, then affinity.
- **Selection** (`select`): buckets pick in *confidence* order — affinity, then discovery, then preference — so the collection-derived pick claims a contested cap slot.

Within a bucket, ties on its ranking signal (common, since style-match counts and preference tiers take few distinct values) are broken by a fixed pseudo-random shuffle of release ids, not by release date — so picks spread across years in proportion to the catalogue, and identical inputs give identical picks.

Compilations and non-vinyl formats are excluded at the SQL level in every bucket; there is no compilation bucket.

Label-family expansion (parents, sublabels, siblings) reads `label.parent_id` straight from SQLite, so there is no separate label-graph build step.

The Discogs dump → SQLite ETL (`export_csv` / `load_sqlite`) is not implemented in this repo — it's handled by the vendored `vendor/discogs-xml2db` tool, run separately per the dump-import instructions in that submodule.

The taste profile (`paths.taste_profile`, default `embeddings/tech_embedz.npz`, built from a folder of hand-picked tracks via `scripts/build_taste_profile.py`) is a prerequisite for `audio_rank` but is not itself a pipeline stage. The `score` stage was renamed `select` in January 2027; the old name still works on the command line and in config files.

## Run full pipeline

```bash
source .venv/bin/activate
cp .env.example .env   # set DISCOGS_USER_TOKEN, DISCOGS_USERNAME
python main.py --through select
python main.py audio_rank   # requires the taste profile (paths.taste_profile) — see README "Step 1"
```

Outputs:

- `~/DiscogsData/profile/releases.json`
- `~/DiscogsData/exports/candidates.csv`
- `~/DiscogsData/exports/shortlist.csv`
- `~/DiscogsData/exports/top10/top10_vN.csv`

## Archive reference

- SQL discovery: v12 `03.3_candidate_scoring.ipynb`
- API profile: v11 `discogs_ml_v11.ipynb`
- Scoring formula: v11 `discogs_ml_v11.ipynb` (have/want + overknown penalty)
