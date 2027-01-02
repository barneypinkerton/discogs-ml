# Tableau dashboards

Two dashboards built from the recommender's data, styled to match my Apple Music dashboards:
**Vinyl DNA** (what I collect) and **Discoveries** (what the weekly run finds and what I keep).

## The workbook

```
python scripts/export_for_tableau.py
```

This writes the CSVs and builds **`Discogs Taste Analysis.twbx`** in `$DISCOGS_DATA_ROOT/tableau/`,
with the CSVs packaged inside, so it opens anywhere, including Tableau Public. Both dashboards below are
already built (`report/twbx.py`). Re-run the script after a weekly run and reopen the file. Rebuilding
overwrites the .twbx, so if you customise it in Tableau, *Save As* under another name first.

## Data

Each CSV is its own data source in the workbook. To combine them in your own sheets, relate them on
`release_id` (releases ↔ release_styles ↔ picks). `profile_tracks` and `runs` stand alone.

| File | Grain | Key fields |
|---|---|---|
| `releases.csv` | record in my collection or wantlist | title, artist, label, year, decade, source, weight |
| `release_styles.csv` | record × style | style, source, weight |
| `profile_tracks.csv` | taste-profile track | rank, artist, track, similarity, x, y, typical |
| `picks.csv` | record on a weekly top-10 list | version, list_date, rank, profile, route, audio_percentile, have, want, want_per_have, kept (1/0), outcome, image_url |
| `runs.csv` | weekly run × stage × milestone | run_date, stage, milestone, value |

`weight` is 1 for the collection and 1.5 for the wantlist (same as the notebook), so use
`SUM([weight])` rather than a record count. In `picks.csv`, filter `in_keeper_stats = True` for keep
rates (`yes`/`no`): lists before v15 came from early versions of the pipeline. `top_style`, `top10_style`
and `top_label` flag the top styles and labels by weight, for filtering.

## Style (taken from *Apple Music Historical Analysis.twbx*)

| Element | Setting |
|---|---|
| Canvas | white, fixed 1200 × 900 (Vinyl DNA), 1200 × vscroll (Discoveries) |
| Title banner | fill `#d3d3d3`, title 28–36pt regular, subtitle bold 10pt, "How to use" text on the right |
| Cards | each sheet in a container, border `#818b91` solid, rounded corners, inner padding 4–5 |
| Marks | bars `#5c6068`, context/"other" `#a7acad`, emphasis `#1b1b1b` |
| Heatmaps | sequential grey, `#f1f2f3` → `#33373d`, no border |
| Grid & axes | gridlines off, zero lines off, axis rulers off; tick labels `#5c6068` |
| Text | system font, 9–10pt body, sheet titles 11–12pt regular |
| KPI tiles | one text sheet per number, big value, small grey label and footnote |

## Vinyl DNA

Banner: **Vinyl DNA** · *Discogs collection & wantlist*. How to use: click a style in the heatmap
to filter everything else.

| Sheet | Build | Notes |
|---|---|---|
| KPI Collection / Wantlist / Styles / Labels | `COUNTD([release_id])` split by `source`; `COUNTD([style])`; `COUNTD([label])` | mirrors the Apple KPI row |
| Top Styles | `style` on Rows, `SUM([weight])` on Columns, sort descending, top 15 | bar, `#5c6068` |
| Top Labels | same with `label`, top 15 | |
| Styles × Decade | `style` on Rows, `decade` on Columns, `SUM([weight])` on Colour, square marks | the Apple "plays per genre by day" heatmap; use as a filter action |
| Release Years | `year` (continuous) on Columns, `SUM([weight])` on Rows | bar |
| Collection vs Wantlist by Year | as above, `source` on Colour (`#1b1b1b` collection, `#a7acad` wantlist) | shows where the wantlist leans newer |

## Discoveries

Banner: **Discoveries** · *Weekly picks since Nov 2026*. How to use: click a list to see its ten
records; hover a dot for the record.

| Sheet | Build | Notes |
|---|---|---|
| KPI Picks / Kept / Keep rate / Best list | `COUNT([release_id])`, `SUM(INT([kept]))`, their ratio, `WINDOW_MAX` of the per-list rate | filter `in_keeper_stats` |
| Kept per List | `version` (discrete) on Columns, `SUM(INT([kept]))` on Rows, `profile` on Colour, label `kept/10` | tech `#1b1b1b`, collection `#a7acad` |
| Sound vs Demand | `audio_percentile` on Columns, `want_per_have` (log axis) on Rows, circles, `kept` on Colour | the Apple playlist scatter, for picks: do kept records cluster top-right? |
| Keep Rate by Route | `route` on Rows, `AVG(INT([kept]))` on Columns | bar with % labels |
| Pick List | `version`, `rank`, `artist`, `title`, `label`, `kept` as a text table; `discogs_url` as a URL action | driven by a filter action from *Kept per List* |
| Taste Profile Map | `x` on Columns, `y` on Rows, circles, `typical` on Colour and Label (track) | hide both axes; the radius is the real distance from the centre |
| Run Funnel | from `runs.csv`: `milestone` on Rows, `value` on Columns, filter the latest `run_date` | or KPI tiles with arrows, as in the notebook |

Numbers to sanity-check against the notebook: 17 of 70 picks kept (24%), v21 the best list at 6/10.
