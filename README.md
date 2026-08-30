# Discogs Recommender

A personal vinyl recommender for underground electronic music, built on the full Discogs catalog. It combines metadata-based affinity scoring (label families, artist graph, style/country/year affinities) with Essentia EffNet audio embeddings of your collection to surface the 10 records most aligned with your actual taste.

Large data files live outside this repo under `~/DiscogsData`.

---

## Requirements

- Python 3.10+
- Discogs API token — [discogs.com/settings/developers](https://www.discogs.com/settings/developers)
- Discogs monthly data dump (or a pre-built SQLite DB)
- `ffmpeg` in PATH (used by yt-dlp for audio conversion)
- For audio ranking: `requirements-audio.txt` and the Essentia Discogs-EffNet model (see below)

### Models & sources

| Component | Source |
|-----------|--------|
| Catalog data | [Discogs monthly XML data dump](https://data.discogs.com/) |
| Collection/wantlist | [Discogs API](https://www.discogs.com/developers) |
| Dump → SQLite ETL | vendored [`discogs-xml2db`](https://github.com/philipmat/discogs-xml2db) submodule |
| Audio embeddings | Essentia **Discogs-EffNet** model — download `discogs_artist_embeddings-effnet-bs64-1.pb` from [essentia.upf.edu/models.html](https://essentia.upf.edu/models.html) (Audio classification → Discogs-EffNet) |
| Audio retrieval | YouTube links on Discogs release pages, fetched via `yt-dlp` |

```bash
cd ~/discogs-ml
python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install -r requirements-audio.txt   # EffNet embeddings + yt-dlp

git submodule update --init --recursive
pip install -r vendor/discogs-xml2db/requirements.txt

cp .env.example .env
# Edit .env: set DISCOGS_USER_TOKEN, DISCOGS_USERNAME, DISCOGS_DATA_ROOT
```

---

## How it works

This splits into two phases. **Step 0** is one-time infrastructure: turning the raw Discogs data dump into a queryable catalog. You redo it only when you pull a newer monthly dump. **Steps 1–2** are the personalized, repeatable part: feeding in your own music/collection and generating recommendations from it — this is what you re-run whenever your taste profile or collection changes.

### Step 0: Build the catalog database (one-time)

**You must download the Discogs monthly dump yourself before anything else — nothing in this repo fetches it for you.** Go to [data.discogs.com](https://data.discogs.com/), grab the four `.xml.gz` files for the month you want (artists, labels, masters, releases — as of writing, ~471MB + ~86MB + ~593MB + ~10.4GB ≈ **11.5GB total**), and place them under `$DISCOGS_DATA_ROOT/dumps/` (default `~/DiscogsData/dumps/`).

Once the dumps are in place, the vendored [`discogs-xml2db`](https://github.com/philipmat/discogs-xml2db) submodule turns them into a queryable SQLite DB in two stages, without ever holding the full XML in memory:

1. **XML → CSV.** `run.py` streams each dump file and exports normalized CSVs (one pass per entity type), optionally reading directly from the `.xml.gz` dumps:

   ```bash
   cd vendor/discogs-xml2db
   python3 run.py --bz2 --apicounts \
     --export artist --export label --export master --export release \
     --output ~/DiscogsData/csv ~/DiscogsData/dumps
   ```

2. **CSV → SQLite.** The `sqlite/` scripts create the schema, bulk-load the CSVs, then index the result:

   ```bash
   sqlite3 ~/DiscogsData/db/discogs.sqlite < sqlite/sql/CreateTables.sql
   python3 sqlite/importcsv.py --db=~/DiscogsData/db/discogs.sqlite ~/DiscogsData/csv/*
   sqlite3 ~/DiscogsData/db/discogs.sqlite < sqlite/sql/CreateIndexes.sql
   ```

This runs outside `main.py` — `build_labels`, `discover`, and `score` all read from the resulting `discogs.sqlite` (~60GB with indexes for the full catalog).

**Rough timing** (highly dependent on connection and hardware — not precisely benchmarked, treat as order-of-magnitude):

| Part | Rough time |
|------|------------|
| Downloading the ~11.5GB of dumps | ~15 min – 1 hr, depending on connection speed |
| XML → CSV (`run.py`, full catalog) | Multiple hours on a modern laptop |
| CSV → SQLite (schema + bulk load + indexes) | Another hour or more |

Budget an afternoon (or plan to let it run unattended/overnight) for a first-time build of the full catalog. You only redo this when you want to refresh to a newer monthly dump.

### Step 1: Build your taste profile

Before running `audio_rank` you need a collection embeddings file (`my_collection_embeddings.npz`), generated once from your local music files and re-run only when you add new tracks.

```bash
python scripts/build_collection_profile.py \
  --mp3-dir /path/to/your/music \
  --output ~/DiscogsData/embeddings/my_collection_embeddings.npz
```

It scans `.mp3/.wav/.flac/.aiff/.m4a` files, runs EffNet on each track (mean-pooled to a 1280-d vector), computes the collection centroid, and saves `filenames`/`embeddings`/`centroid` to the `.npz` file.

| Flag | Default | Description |
|------|---------|-------------|
| `--mp3-dir` | *(required)* | Folder containing your music files |
| `--model` | `$DISCOGS_DATA_ROOT/embeddings/discogs_artist_embeddings-effnet-bs64-1.pb` | Path to EffNet model |
| `--output` | `$DISCOGS_DATA_ROOT/embeddings/my_collection_embeddings.npz` | Where to write the profile |
| `--force` | off | Rebuild even if output already exists |

`my_collection_embeddings.npz` must contain `embeddings (N, 1280)`, `centroid (1, 1280)`, `filenames (N,)`, and `weights (N,)`. Set `DISCOGS_DATA_ROOT` in `.env` to change the default data directory (default: `~/DiscogsData`).

**Rough timing:** CPU-bound EffNet inference, one pass per track — scales with collection size; budget roughly a few tracks per second on a modern laptop CPU (a few hundred tracks: low single-digit minutes). Not precisely benchmarked here since it varies with track length and hardware.

### Step 2: Run the pipeline

| Stage | Output | Description | Rough time |
|-------|--------|-------------|------------|
| `build_labels` | `catalog/label_family.json` | Builds label family graph from Discogs XML | Instant on cache hit; first-time parse not benchmarked here, but expect one of the slower one-time steps — it produces a ~180MB + ~18GB pair of JSON files from the labels dump |
| `sync_profile` | `profile/releases.json` | Fetches your collection + wantlist via Discogs API | Rate-limited by `discogs.requests_per_min` (default 30); typically a few minutes for a collection+wantlist in the low thousands |
| `discover` | `exports/candidates.csv` | SQL candidate pool: artist/label affinity + style discovery (50k rows) | **Measured ~4 min** against a full ~60GB catalog DB |
| `score` | `exports/recommendations.csv` | Filters, ranks and enriches top 100 (`score.top_n_export`); applies have/want caps | **Measured ~9.5 min** — dominated by the have/want API enrichment at 30 req/min; scales roughly linearly with `score.top_n_export` |
| `audio_rank` | `exports/top10/top10_vN.csv` | Downloads audio, computes EffNet embeddings, returns top 20 (`audio.top_n_final`) as a new versioned file each run | Not benchmarked here; driven by YouTube downloads (up to `max_videos_per_release × top_n_final` videos, throttled by `download_workers`) — rough estimate 10–30+ min depending on network and video availability |

Timings marked "measured" were timed end-to-end on this project's actual ~60GB catalog and a real Discogs collection; everything else is an order-of-magnitude estimate — actual numbers will vary with your hardware, connection, and collection/wantlist size.

**Metadata scoring** (`score`) ranks candidates using artist/label affinity scores built from your collection and wantlist, then applies style, country, and year affinities. Hard caps on `have_count` and `want_count` (≤600 each by default, and — like everything below — toggleable via `score.max_have_count`/`score.max_want_count` in the config) keep results underground. Owned artists and label families are deduplicated so no single artist or label dominates.

**Audio ranking** (`audio_rank`) fetches every YouTube video linked on each Discogs release page (up to 6 per release), downloads the full audio in parallel, runs Essentia EffNet to produce a 1280-d embedding per track, mean-pools across all tracks on the release, then ranks by cosine similarity to the weighted centroid of your collection embeddings.

#### Running it

```bash
cd ~/discogs-ml
source .venv/bin/activate

python3 main.py --list-stages

# Run everything end-to-end
python3 main.py --through score
python3 main.py audio_rank

# Or stage by stage
python3 main.py build_labels
python3 main.py sync_profile
python3 main.py discover
python3 main.py score
python3 main.py audio_rank
```

Any command that runs a stage (`--through` or a bare stage name) asks first:

```
Set up genre/country/year preferences interactively? [y/N]:
```

`y` launches the wizard (styles, countries, year range, boost strength); `n`/Enter skips straight through using pure collection/wantlist-derived affinities, no manual genre selection involved. Two flags bypass the question for scripting: `--interactive` (skip straight to the wizard) and `--no-interactive` (skip straight past it, collection-only) — and it's auto-skipped whenever stdin isn't a TTY (cron, CI, piped input), so scripted runs never hang.

Use `--force` on any stage to rebuild cached outputs even if their files already exist (e.g. after updating your collection: `sync_profile --force`). Whenever the wizard sets preferences, `discover`/`score` are forced to regenerate automatically — otherwise a fresh style/country pick would silently have no effect on cached output.

#### Focusing on specific genres

Learned affinities from your collection/wantlist always apply, but the `--interactive` wizard lets you point the model at styles you don't already own — pick styles/countries/years from a menu at the start of a run instead of relying purely on what's in your collection.

Doing so does two things: `discover` pulls in releases matching those styles even if they're absent from your collection (a dedicated pool bucket, sized by `discover.preferred_style_pool_fraction`), and `score` gives matching candidates an extra ranking boost. Since `discover`/`score` cache their output and preferences are only chosen interactively (not saved anywhere), you'll need to go through the wizard again on any run where you want that focus applied.

#### Output: `top10/top10_vN.csv`

| Column | Description |
|--------|-------------|
| `release_id` | Discogs release ID |
| `title` | Release title |
| `artists` | Artist name(s) |
| `labels` | Label name(s) |
| `styles` | Discogs style tags |
| `country` / `released` | Origin and year |
| `score` | Final metadata score |
| `audio_sim` | Cosine similarity to collection centroid (0–1) |
| `audio_blend_score` | Blended rank score (`audio_weight * audio_sim + (1 - audio_weight) * norm_score`) |
| `have_count` / `want_count` | Community stats (master-level) |
| `discogs_url` | Direct link to the release |
| `youtube_url` | First YouTube video from the release page |

#### Configuration

Every tunable lives in `config/default.yaml` — override via environment variable or a custom YAML passed with `--config`. Nothing below is fixed behavior; it's all a toggle. `paths:` and `pipeline:` just say where files live and which stages `--through` covers by default, so they're skipped here — everything that actually changes what gets recommended or how long a run takes is below.

**Discogs API** (`discogs:`)

| Setting | Default | Effect |
|---------|---------|--------|
| `requests_per_min` | 30 | Sleep interval between every Discogs API call (`sync_profile`, `score`'s have/want enrichment). Higher = faster but risks 429 rate-limit responses; lower = slower, safer. |
| `per_page` | 50 | Items per paginated API page when fetching your collection/wantlist. Higher = fewer requests per sync; lower = more, smaller requests. |
| `timeout_s` | 40 | Per-request HTTP timeout. Higher = more tolerant of slow responses (but hangs longer on dead connections); lower = fails faster on a slow call. |
| `max_retries` | 7 | Retry attempts (with exponential backoff) before giving up on a single call. Higher = more resilient to transient errors, slower to fail; lower = fails faster. |

**Collection/wantlist weighting** (`profile:`)

| Setting | Default | Effect |
|---------|---------|--------|
| `collection_weight` | 1.0 | Per-release weight added to artist/label/style/country/year affinity for releases you **own**. Higher = your existing collection dominates the affinity signal more. |
| `wantlist_weight` | 1.5 | Same, for releases on your **wantlist**. Set above `collection_weight` by default so "things I want but don't own yet" drive discovery harder than what you already have. |

**Candidate discovery** (`discover:`)

| Setting | Default | Effect |
|---------|---------|--------|
| `family_decay` | 0.85 | Multiplier applied when spreading a label's affinity score to its parent/sublabels. Lower = less cross-label spillover, stays tighter to the labels you actually interact with. |
| `sibling_decay_factor` | 0.7 | Extra multiplier (on top of `family_decay`) for sibling labels with no score of their own yet. Lower = siblings barely surface. |
| `artist_to_label_decay` | 0.7 | Flat affinity score given to a label discovered because your top artists release on it. Higher = those labels rank closer to ones you directly own/want. |
| `label_to_artist_decay` | 0.5 | Flat affinity score given to an artist discovered because they're on your top labels' rosters. Higher = more of those artists' work surfaces prominently. |
| `top_artists_for_expansion` / `top_labels_for_expansion` | 10000 / 1500 | Caps how many of your top-scoring artists/labels seed the cross-expansion query above. Lower = faster query but fewer discovered labels/artists (in practice, far above what a typical collection needs, so effectively unbounded). |
| `candidate_pool_limit` | 50000 | Total candidate rows pulled before filtering/scoring. Higher = broader pool and better odds of surfacing something great, but a slower `discover` stage and more work for `score` to filter through. |
| `compilation_pool_fraction` / `discovery_pool_fraction` / `preferred_style_pool_fraction` | 0.10 / 0.25 / 0.20 | Share of `candidate_pool_limit` reserved for VA compilations / pure style-affinity discovery (no collection link required) / wizard-picked preferred styles, respectively. Raising any one of these shrinks what's left for the plain affinity bucket (the remainder after all three are subtracted). |
| `min_style_match_count` | 3 | Minimum number of distinct matching styles a release needs to qualify for the discovery bucket. Higher = stricter, fewer but more relevant discovery candidates. |
| `genre` | Electronic | Hard filter applied to every candidate query — this is the entire catalog scope. Changing it changes what universe of releases the whole pipeline draws from. |
| `sql_batch_size` | 500 | Batch size for chunked SQL lookups (styles/artists/labels enrichment). Tuning changes query count/speed only — never changes results. |

**Scoring** (`score:`)

| Setting | Default | Effect |
|---------|---------|--------|
| `max_per_artist` / `max_per_label` | 2 / 3 | Cap on slots per canonical artist/label (alias- and parent-aware) in the final export. Lower = more diversity, fewer repeats from the same artist or label. |
| `top_n_export` | 100 | Max rows written to `recommendations.csv`. Also caps how many rows get have/want-enriched (see `enrich_have_want_limit`) — this is the main lever for how long `score` takes. |
| `enrich_have_want_limit` | 100 | Max rows fetched from the Discogs API for live have/want counts. Rows beyond this get left as unknown (`NaN`) rather than excluded outright. Raising it (or `top_n_export`) directly increases `score`'s runtime — see the timing table above. |
| `desirability_weight` | 0.25 | Weight on a `log1p(want / (have+1))` term. Higher = favor releases that are rare but in-demand (high want, low have) more strongly. |
| `overknown_penalty_weight` | 0.6 | Weight subtracted for releases whose have-count exceeds `overknown_threshold`. Higher = penalize widely-owned/mainstream releases more. |
| `overknown_threshold` | 500 | Have-count above which the overknown penalty starts applying at all. |
| `max_have_count` / `max_want_count` | 600 / 600 | **The hard caps mentioned above** — releases with more haves/wants than this are excluded outright, post-scoring. Raise these to let more mainstream/popular releases through; lower them to push results further underground. |
| `exclude_owned_artists` | true | If true, drops any candidate whose artist or label already appears in your profile. `true` = stricter novelty (fewer picks from artists you already know); `false` = allows more "new record from an artist you own" recommendations. |
| `metadata_score_weight` | 0.4 | Weight on the normalized artist/label affinity score in the final blended score. |
| `style_affinity_weight` / `country_affinity_weight` / `year_affinity_weight` | 3.0 / 1.5 / 1.5 | Weight multipliers on the IDF-weighted style/country/year affinity boosts. Higher = final ranking leans harder on matching your profile's styles/countries/era, respectively. |

**Audio ranking** (`audio:`)

| Setting | Default | Effect |
|---------|---------|--------|
| `top_n_final` | 20 | Rows in the final `top10_vN.csv` (roughly split 50/50 between the affinity and discovery buckets). |
| `audio_weight` | 0.6 | Blend weight between normalized audio similarity and normalized metadata score in `audio_blend_score`. Higher = audio timbre matters more than metadata affinity in the final ranking. |
| `cache_audio` | true | If true, reuses already-downloaded `.wav` files and the YouTube URL cache instead of re-fetching. Turn off to force fresh downloads. |
| `download_timeout_s` | 120 | Per-track `yt-dlp` download timeout. Lower = more tracks get skipped when downloads are slow. |
| `max_videos_per_release` | 6 | Cap on YouTube videos fetched per release for embedding. Higher = better audio signal per release but slower/more downloads. |
| `download_workers` | 4 | Parallel download threads. Higher = faster downloads, but more concurrent load (this isn't Discogs-API-limited — it's `yt-dlp`/network only). |
| `history_exclusion_runs` | 0 | Number of previous `top10_v*.csv` runs whose releases get excluded from re-recommendation. `0` = no exclusion; raising it avoids repeats across more past runs, but can starve the pool if set too high relative to `candidate_pool_limit`. |
| `n_clusters` | 4 | K-means cluster count for your collection's audio profile. `1` = a single mean centroid (candidates ranked by similarity to one "average you"); higher = your collection is modeled as multiple taste clusters, more forgiving of stylistic diversity within your own taste. |

**Label graph** (`label_graph:`)

| Setting | Default | Effect |
|---------|---------|--------|
| `parse_progress_every` | 500000 | How often (in rows) `build_labels`' first-time XML parse logs progress. Purely cosmetic — no effect on output or speed. |

---

## Architecture

Module-level data flow, stage-to-file mapping, and archive cross-references live in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```bash
export PYTHONPATH=src
python3 -m pytest tests/
```

**`../Archive Discogs Recommendation`** retains all Jupyter notebooks (v4–v13), scoring experiments, and plans. Port logic from there into `src/discogs_recommender/` as needed.

---

## Reference literature

- Alonso-Jiménez, P., Serra, X., & Bogdanov, D. (2022). [Music Representation Learning Based on Editorial Metadata from Discogs](https://archives.ismir.net/ismir2022/paper/000099.pdf). *ISMIR 2022* — the Discogs-EffNet model used for audio embeddings.
- Alonso-Jiménez, P., Bogdanov, D., Pons, J., & Serra, X. (2020). [Tensorflow Audio Models in Essentia](https://arxiv.org/abs/2003.07393). *ICASSP 2020*.
- Bogdanov, D., Wack, N., Gómez, E., Gulati, S., Herrera, P., Mayor, O., Roma, G., Salamon, J., Zapata, J. R., & Serra, X. (2013). [Essentia: An Audio Analysis Library for Music Information Retrieval](https://ismir2013.ismir.net/wp-content/uploads/2013/09/177_Paper.pdf). *ISMIR 2013*.
