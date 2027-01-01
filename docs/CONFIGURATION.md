# Configuration reference

Every tunable lives in `config/default.yaml` — override via environment variable or a custom YAML passed with `--config`. `paths:` just says where files live, so it's skipped below — everything here changes what gets recommended or how long a run takes. Any key you leave out falls back to the default shown here; an unrecognised key (e.g. a typo) is logged as a warning and ignored.

**Discogs API** (`discogs:`)

| Setting | Default | Effect |
|---------|---------|--------|
| `requests_per_min` | 55 | Sleep interval between every Discogs API call (`sync_profile`, `audio_rank`'s video-link lookups and have/want checks). Discogs allows 60/min for authenticated requests; each new candidate needs one lookup, so at 500 candidates this is ~9 min of a weekly run. Lower it if you see 429 responses. |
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
| `candidate_pool_limit` | 50000 | Total candidate rows pulled before filtering/selection, split across the buckets below. Higher = broader pool and better odds of surfacing something great, but a slower `discover` stage and more work for `score` to filter through. Compilations are excluded entirely — there is no compilation bucket. |
| `discovery_pool_fraction` | 0.5 | Share of `candidate_pool_limit` given to the discovery bucket, which matches releases against the styles learned from your collection/wantlist; affinity takes the remainder. **Ignored when the wizard supplies preferences** — then affinity/discovery/preference split the pool evenly three ways. |
| `preference_full_match_share` | 1.0 | Only matters when the wizard sets preferences. Share of the preference bucket reserved for releases matching *every* criterion you picked; below `1.0` the rest is split evenly across releases matching fewer (at `0.5` with three criteria: 50% / 25% / 25%). A level with too few releases passes its slots on, so at `1.0` partial matches still fill in once full matches run out. Lowering it is not currently recommended: in testing, partial matches were mostly noise — a 1-of-3 match can be an off-style record that matched on country alone. Applied in both `discover` (pool) and `score` (final picks). |
| `min_style_match_count` | 2 | Minimum number of distinct matching styles a release needs to qualify for the discovery bucket. Higher = stricter, fewer but more relevant discovery candidates. Keep this at or below `max_release_styles` — your own records average ~2 styles, so a higher value structurally excludes focused records and admits only tag-heavy ones. |
| `max_release_styles` | 5 | Skip releases tagged with more than this many styles in total. Discovery ranks by matched-style count, so without this cap a DJ mix tagged with 40+ styles outranks a focused 12" by sheer volume. Higher = more tag-heavy releases admitted. |
| `vinyl_only` | true | Restrict every bucket to 12" vinyl and LPs. Besides matching what you actually buy, this is what keeps DJ mixes and compilations out — those are near-universally CD or digital. `false` = all formats. |
| `genre` | Electronic | Hard filter applied to every candidate query — this is the entire catalog scope. Changing it changes what universe of releases the whole pipeline draws from. |
| `sql_batch_size` | 500 | Batch size for chunked SQL lookups (styles/artists/labels enrichment). Tuning changes query count/speed only — never changes results. |

**Selection** (`select:`, formerly `score:` — the old section name is still read)

The `select` stage is purely local — it makes no Discogs API calls. It filters the candidate pool, then fills each bucket's quota under shared artist/label caps. There is no blended score: each bucket keeps the ranking signal its own discovery query produced (`affinity_score`, `style_match_count`, `preference_match_count`). Have/want caps are applied later, in `audio_rank`.

| Setting | Default | Effect |
|---------|---------|--------|
| `max_per_artist` / `max_per_label` | 2 / 3 | Cap on slots per canonical artist/label (alias- and parent-aware), shared across all buckets. Lower = more diversity, fewer repeats from the same artist or label. |
| `top_n_export` | 500 | Rows written to `shortlist.csv` — the candidates handed to `audio_rank`. Every one is downloaded and screened on excerpts, so this drives `audio_rank`'s runtime (500 ≈ 45 min). It is also how much of the ~49k pool the audio step gets to hear each run (was 100 = 0.2%). |
| `exclude_owned_artists` | true | If true, drops any candidate crediting an artist already in your collection/wantlist. Labels are deliberately **never** excluded — owning a label is the signal that you want *more* from it, so a release on a label you own by an artist you don't is exactly what the affinity bucket is for. `false` = allows more "new record from an artist you own" recommendations. Applied in `discover`'s SQL, before the pool limits, so excluded releases never take up pool slots (`score` repeats it as a safety net). |
| `exclude_previously_shown` | true | Skip anything that appeared in an earlier final list (`exports/top10/top10_v*.csv`), so every list — and every weekly review — is new. |
| `skip_audio_scored` | true | Skip releases already audio-scored in an earlier run (they're in the embedding cache), so each run spends its download/embedding time on new candidates instead of re-judging old ones. |

**Audio ranking** (`audio:`)

| Setting | Default | Effect |
|---------|---------|--------|
| `top_n_final` | 10 | Rows in the final `top10_vN.csv` and review list — the top N of the `top_n_export` pool by `audio_sim`, no bucket quotas. Can be fewer: releases below `min_collection_percentile` are dropped first. |
| `cache_audio` | true | Within a run, reuse already-downloaded `.wav` files and the YouTube URL cache instead of re-fetching. With `keep_audio: false` the audio is deleted at the end of each run, so only the URL cache persists. |
| `download_timeout_s` | 120 | Per-track `yt-dlp` download timeout. Lower = more tracks get skipped when downloads are slow. |
| `max_videos_per_release` | 3 | Tracks downloaded and scored per release. Scoring on the first 3 ranks releases almost exactly like all 6 (rank agreement 0.98, 17 of the top 20 the same) at half the downloads. |
| `download_workers` | 8 | Parallel `yt-dlp` downloads. Downloads are latency-bound (per-video page and JS-challenge setup), so 8 measured ~1.8× faster than 4 with no throttling. Drop to 4 if YouTube starts refusing requests. |
| `history_exclusion_runs` | 0 | Number of previous `top10_v*.csv` runs whose releases get excluded from re-recommendation. `0` = no exclusion; raising it avoids repeats across more past runs, but can starve the pool if set too high relative to `candidate_pool_limit`. |
| `n_clusters` | 4 | K-means cluster count for your collection's audio profile. `1` = a single mean centroid (candidates ranked by similarity to one "average you"); higher = your collection is modeled as multiple taste clusters, more forgiving of stylistic diversity within your own taste. |
| `min_profile_percentile` | 25 | (Formerly `min_collection_percentile`, still read.) Audio floor for the final list. Each of the taste profile's tracks is scored against your taste clusters (leaving the track itself out of its cluster), and a candidate's `audio_percentile` is the share of your tracks it beats. Only releases at or above this percentile are kept, and releases with no usable audio are dropped. If fewer than `top_n_final` pass, the list comes back short instead of padding with weak matches. Higher = shorter, more consistently on-taste lists; `0` = no floor (old behaviour: the list is always filled, no-audio releases last). |
| `screen_slice_positions` | [0.2, 0.5, 0.8] | Stage 1 of audio scoring: every candidate is scored on slices this far through each track (0 = start, 1 = end), joined into one clip. Spreading slices across the track beats one middle slice, which can land on a breakdown or build-up: on 100 releases, rank agreement with full-track scores was 0.990 for 3×20 s vs 0.953 for one middle 30 s slice, and the screen's top 20 matched full tracks for 17 vs 13. Avoid 0 and 1: intros and outros are often beat-only. |
| `screen_slice_s` | 20 | Seconds per slice. EffNet-Discogs costs about the same per call up to ~64 s of audio, so 3×20 s costs the same as one 30 s slice (~2 s/release); 3×30 s needs a second batch (~2.9 s) for almost no gain. |
| `confirm_top_n` | 40 | Stage 2: the best this-many screened releases are re-scored on their full tracks (already downloaded) before the floor and final ranking. Excerpt noise mostly reshuffles releases that are already good, so this recovers full-track accuracy for the picks. Higher = safer, slower. |
| `keep_audio` | false | Delete downloaded audio once a run has embedded it; only embeddings are re-used. Full 16 kHz WAVs are ~13 MB each, so keeping them grows `candidate_audio/` by ~19 GB a week at 500 candidates. |
| `max_have_count` / `max_want_count` | 600 / 0 | Applied during the final pick, after the want/have re-ranking: releases owned by more than `max_have_count` Discogs users are skipped, which keeps results underground. `0` turns a cap off. The want cap is off by default: being widely wanted is a reason to rank a record *higher* (see `want_have_weight`), not to drop it. Master-level counts are preferred over pressing-level ones; releases whose counts can't be fetched are kept (unknown ≠ too popular). |
| `want_have_weight` | 10 | Favours records more people want than own. For the releases that clear the audio floor, `audio_rank` fetches Discogs have/want counts and ranks by audio percentile plus this many points per doubling of want over have: demand = log₂((want+1)/(have+1)), clipped to ±3, so 4× as wanted as owned adds ~20 points and the reverse subtracts ~20. Missing counts are neutral. The caps above still apply afterwards. `0` = rank on audio alone. Output columns: `rank_score`, `want_have_ratio`. |
| `cookies_from_browser` | `chrome` | Browser to pull real, logged-in YouTube cookies from (`chrome`, `safari`, `firefox`, etc.), passed to `yt-dlp --cookies-from-browser`. **Effectively required** — YouTube now blocks most anonymous download requests outright ("Sign in to confirm you're not a bot"), so without this, most tracks fail to download regardless of network/yt-dlp version. Empty string disables it (anonymous requests, expect a high failure rate). |
| `auto_update_ytdlp` | true | Before downloading, upgrade `yt-dlp[default]` (yt-dlp plus `yt-dlp-ejs`, the solver for YouTube's JavaScript challenge) in the project venv, at most once every 24 hours. Skipped with a warning when not running in a virtualenv, and a failed update (e.g. offline) just continues on the installed version. Turn off to pin yt-dlp yourself. |

**Saved preferences** (`preferences:`)

The preference bucket's criteria for runs where the wizard doesn't ask — scheduled weekly runs, `--no-interactive`, or answering "no" at the startup prompt. Answering the wizard always takes priority, including choosing nothing. Values must match Discogs style and country names exactly. Remove the section to run without a preference bucket.

| Setting | Default | Effect |
|---------|---------|--------|
| `styles` | none | Discogs styles, e.g. `[House, UK Garage, Bass Music]`. |
| `countries` | none | Discogs release countries, e.g. `[UK, Spain]`. |
| `year_from` / `year_to` | none | Release-year range, inclusive. |
