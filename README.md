# Discogs Recommender

A personal vinyl recommender for underground electronic music, built on the full Discogs catalog. It combines metadata-based affinity scoring (label families, artist graph, style/country/year affinities) with Essentia EffNet audio embeddings of your collection to surface the 10 records most aligned with your actual taste.

Large data files live outside this repo under `~/DiscogsData`.

---

## Requirements

- Python 3.10+
- Discogs API token — [discogs.com/settings/developers](https://www.discogs.com/settings/developers)
- Discogs monthly data dump (or a pre-built SQLite DB)
- `ffmpeg` in PATH (used by yt-dlp for audio conversion)
- [Deno](https://deno.com) in PATH (`brew install deno`) — yt-dlp needs a JavaScript runtime to pass YouTube's download checks. yt-dlp itself is upgraded automatically once a day (`audio.auto_update_ytdlp`)
- For audio ranking: `requirements-audio.txt`, the Essentia Discogs-EffNet model (see below), and a browser on this machine logged into YouTube — set `audio.cookies_from_browser` (e.g. `chrome`) in the config, since YouTube now blocks most anonymous `yt-dlp` requests outright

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

This runs outside `main.py` — `discover` and `score` both read from the resulting `discogs.sqlite` (~60GB with indexes for the full catalog).

**Rough timing** (order-of-magnitude, not precisely benchmarked — varies with connection and hardware): downloading the dumps ~15 min–1 hr, XML→CSV multiple hours, CSV→SQLite another hour+. Budget an afternoon or let it run overnight — you only redo this when refreshing to a newer monthly dump.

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
| `sync_profile` | `profile/releases.json` | Fetches your collection + wantlist via Discogs API | Rate-limited (30 req/min default); a few minutes for a low-thousands collection+wantlist |
| `discover` | `exports/candidates.csv` | SQL candidate pool: artist/label affinity, style-matched discovery, and (with the wizard) an explicit preference bucket — 50k rows total, vinyl only, no compilations | **Measured ~2 min** on a ~60GB catalog |
| `score` | `exports/recommendations.csv` | Filters the pool and fills each bucket's quota under shared artist/label caps, writing the top 100 (`score.top_n_export`) | Not re-benchmarked since it went API-free; local SQLite + pandas only, so fast relative to the stages either side |
| `audio_rank` | `exports/top10/top10_vN.csv`, `exports/review/review_<date>.md` | Downloads audio, screens every candidate on 30 s excerpts, confirms the best 40 on full tracks, applies the audio floor and have/want caps, returns the top 10 (`audio.top_n_final`) | ~45 min at 500 candidates (estimate from measured stages: Discogs lookups ~9, downloads ~21, embedding ~15) |

"Measured" = timed end-to-end on this project's real ~60GB catalog and collection; everything else is order-of-magnitude and will vary with your hardware/connection/collection size.

**Selection** (`score`) is purely local — no Discogs API calls. There is no blended score: each bucket keeps the ranking signal its own `discover` query produced (artist/label affinity for the affinity bucket, matched-style count for discovery, matched-criteria count for preference), and the stage's job is to fill each bucket's quota under shared artist/label caps and master/work dedup. If one bucket underfills, the others backfill so the export still reaches `top_n_export`. Candidates crediting an artist already in your collection/wantlist are excluded for novelty; labels are deliberately *not* excluded, since owning a label is the signal you want more from it.

A hard cap on `have_count` (≤600 owners by default) keeps results underground; there's no cap on `want_count`, since being widely wanted now ranks a record higher rather than ruling it out (see `audio.want_have_weight`). These apply in `audio_rank`, at the final pick, so only the releases actually in contention get looked up.

**Audio ranking** (`audio_rank`) runs in two stages. It downloads up to 3 YouTube tracks linked on each candidate's Discogs page (8 in parallel), then **screens** every candidate by running Essentia EffNet on three 20-second slices from each track (20%, 50% and 80% of the way through, joined into one clip), and **confirms** the best 40 by re-running EffNet on their full tracks. Each track is scored by cosine similarity to its nearest taste cluster from your collection/vibe profile, and the track scores are averaged per release, with releases that have few tracks pulled slightly towards the overall average. Scores are expressed as a percentile of how your *own* tracks score; releases below the 25th percentile (`audio.min_collection_percentile`) are dropped, so a weak run returns a shorter list rather than padding it. The rest are ranked by audio score, nudged towards records more people want than own on Discogs (`audio.want_have_weight`: +10 percentile points per doubling of want over have), then it walks down that list skipping anything above the have/want caps until `top_n_final` releases pass. Downloaded audio is deleted afterwards; only embeddings are kept.

#### Running it

```bash
cd ~/discogs-ml
source .venv/bin/activate

python3 main.py --list-stages

# Run everything end-to-end
python3 main.py --through score
python3 main.py audio_rank

# Or stage by stage
python3 main.py sync_profile
python3 main.py discover
python3 main.py score
python3 main.py audio_rank
```

Any command that runs a stage (`--through` or a bare stage name) asks first, worded for whatever the stages about to run can actually use:

```
Set up genre/country/year preferences and/or an audio vibe profile interactively? [y/N]:
```

Style/country/year questions only appear when `discover` is in the run; the vibe-profile question only when `audio_rank` is. `y` launches a wizard to pick styles/countries/years to focus on beyond what's already in your collection — learned collection/wantlist affinities always apply regardless. `n`/Enter skips straight through using pure collection-derived affinities. Two flags bypass the question for scripting: `--interactive` (skip straight to the wizard) and `--no-interactive` (skip straight past it, collection-only) — and it's auto-skipped whenever stdin isn't a TTY (cron, CI, piped input), so scripted runs never hang.

Wizard picks get their own **preference bucket** in `discover`: releases matching any of your chosen styles, countries, or years, grouped by how many of those criteria they match. Full matches fill the bucket first; partial matches only fill in if full matches run out (set by `discover.preference_full_match_share`, default `1.0`). It sits alongside the affinity and discovery buckets with its own quota rather than overriding them — with preferences set, the three split the pool evenly three ways — so explicit picks *add* representation for things your collection doesn't already point at instead of becoming the whole run. Picks can also be saved in the `preferences:` section of `config/default.yaml`; they're used whenever the wizard doesn't ask (scheduled runs, `--no-interactive`, or "no" at the prompt), and answering the wizard always overrides them. Since `discover`/`score` cache their output, both are auto-forced to regenerate whenever the wizard sets preferences — otherwise a fresh pick would silently have no effect on cached output. Use plain `--force` to rebuild any stage's cache regardless (e.g. after updating your collection: `sync_profile --force`).

#### Output: `top10/top10_vN.csv`

| Column | Description |
|--------|-------------|
| `release_id` | Discogs release ID |
| `title` | Release title |
| `artists` | Artist name(s) |
| `labels` | Label name(s) |
| `styles` | Discogs style tags |
| `country` / `released` | Origin and year |
| `bucket` | Which bucket the release came from (`affinity`, `discovery`, or `preference`) |
| `affinity_score` | Artist/label affinity from your collection (affinity bucket only; 0 elsewhere) |
| `style_match_count` | How many of your styles the release matches (discovery bucket only; 0 elsewhere) |
| `preference_match_count` | How many wizard criteria the release matches (preference bucket only) |
| `audio_score` | `audio_sim` with releases that have few tracks pulled towards the run average (what the list is ranked by) |
| `audio_tracks` | How many tracks the score is based on |
| `audio_sim` | Average per-track cosine similarity to your nearest taste cluster |
| `audio_percentile` | Share of your own tracks this release out-scores (0–100) — e.g. 80 = sounds more like your collection than 80% of your own tracks |
| `have_count` / `want_count` | Community stats (master-level where available) |
| `image_url` | Release cover art |
| `discogs_url` | Direct link to the release |
| `youtube_url` | First YouTube video from the release page |

#### Weekly review runs

`scripts/weekly_run.sh` does one unattended run end to end and writes `exports/review/review_YYYY-MM-DD.md` (`_2`, `_3`, … if a list from that day already exists): 10 new records with YouTube and Discogs links, then sends a macOS notification. Every record it shows is new — anything in an earlier list, or already audio-scored in an earlier run, is skipped (`score.exclude_previously_shown`, `score.skip_audio_scored`) — so each week explores fresh candidates. Keep the ones you like by adding them to your Discogs wantlist: the next run re-syncs your profile, stops recommending them, and learns from them.

```bash
scripts/install_weekly.sh               # schedule it: checks hourly and at login (macOS launchd)
launchctl kickstart gui/$(id -u)/com.discogs-ml.weekly   # run it now
scripts/install_weekly.sh --uninstall
```

**Email.** Add `GMAIL_ADDRESS` and `GMAIL_APP_PASSWORD` (a Google [app password](https://myaccount.google.com/apppasswords), which needs 2-Step Verification) to `.env`, and each run also emails the list as a table with YouTube/Discogs links, plus a spreadsheet with Keep?/Notes columns; a failed run emails the end of its log. `REVIEW_EMAIL_TO` sends it elsewhere (default: the same address). Test it with `.venv/bin/python scripts/email_review.py`, which emails the latest list. Without those settings, email is skipped and the run is unaffected.

It runs on your Mac (it needs the local catalog, EffNet and your browser's YouTube cookies). launchd checks every hour and at login; the run happens at the **first check after Friday 18:00 when the Mac is awake and on mains power**, so a weekend away from the Mac just delays it to the next time it's plugged in. After that week's list is made it does nothing until the next Friday 18:00. It keeps the Mac awake while it runs (`caffeinate`). Grant Chrome's keychain prompt "Always Allow" once, or unattended downloads will stall. Logs go to `DiscogsData/logs/<date>/weekly.log`. `FORCE=1 scripts/weekly_run.sh` runs it now regardless.

#### Configuration

Every tunable lives in `config/default.yaml` — override via environment variable or a custom YAML passed with `--config`. The ones people actually reach for:

| Setting | Default | Effect |
|---------|---------|--------|
| `audio.max_have_count` / `max_want_count` | 600 / 0 (off) | Skip releases owned by more than this many Discogs users (keeps it underground). The want cap is off: wanted records rank higher instead. `0` = no cap. |
| `score.top_n_export` | 500 | Candidates handed to `audio_rank`. Every one is downloaded and screened, so this is the main lever on how long `audio_rank` takes (500 ≈ 45 min) and on how much of the pool the audio step hears. |
| `audio.cookies_from_browser` | `chrome` | Browser to pull logged-in YouTube cookies from. Effectively required — see Requirements above. |
| `discover.candidate_pool_limit` | 50000 | Total candidate pool size. Higher = broader pool, slower `discover`. |
| `discover.genre` | Electronic | Hard filter on every candidate query — the entire catalog scope. |
| `audio.top_n_final` | 10 | Records per list (`top10_vN.csv` and the review list). |

Full reference for every other setting (decay rates, pool-bucket fractions, style-match thresholds, rate limits, etc.), with what raising or lowering each one does: **[docs/CONFIGURATION.md](docs/CONFIGURATION.md)**.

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
