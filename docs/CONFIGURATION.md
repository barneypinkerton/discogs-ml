# Configuration reference

Every tunable lives in `config/default.yaml` — override via environment variable or a custom YAML passed with `--config`. `paths:` and `pipeline:` just say where files live and which stages `--through` covers by default, so they're skipped below — everything here changes what gets recommended or how long a run takes.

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
| `enrich_have_want_limit` | 100 | Max rows fetched from the Discogs API for live have/want counts. Rows beyond this get left as unknown (`NaN`) rather than excluded outright. Raising it (or `top_n_export`) directly increases `score`'s runtime. |
| `desirability_weight` | 0.25 | Weight on a `log1p(want / (have+1))` term. Higher = favor releases that are rare but in-demand (high want, low have) more strongly. |
| `overknown_penalty_weight` | 0.6 | Weight subtracted for releases whose have-count exceeds `overknown_threshold`. Higher = penalize widely-owned/mainstream releases more. |
| `overknown_threshold` | 500 | Have-count above which the overknown penalty starts applying at all. |
| `max_have_count` / `max_want_count` | 600 / 600 | Releases with more haves/wants than this are excluded outright, post-scoring. Raise these to let more mainstream/popular releases through; lower them to push results further underground. |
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
