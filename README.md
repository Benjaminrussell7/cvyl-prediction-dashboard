# CVYL Schedule Scraper

Python project for scraping CVYL lacrosse schedules and scores into a cleaned, canonical one-row-per-game CSV.

This project intentionally stops at data collection and cleaning. It does not build prediction models, and core logic lives in importable Python modules rather than notebooks.

## Project Layout

```text
.
├── config/
│   └── sources.example.yml
├── data/
│   ├── processed/
│   └── raw/
├── src/
│   └── cvyl_scraper/
│       ├── __init__.py
│       ├── cli.py
│       ├── cleaning.py
│       ├── config.py
│       ├── export.py
│       ├── models.py
│       ├── parsing.py
│       └── scraping.py
├── tests/
│   └── test_cleaning.py
├── .gitignore
├── pyproject.toml
└── requirements.txt
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Configure Sources

Copy the example config and replace the placeholder URLs with real CVYL schedule pages.

```bash
cp config/sources.example.yml config/sources.yml
```

Example:

```yaml
sources:
  - name: cvyl_boys_14u
    url: "https://example.com/schedule"
    season: 2026
    division: "14U Boys"
```

## Run

```bash
python -m cvyl_scraper.cli \
  --config config/sources.yml \
  --output data/processed/cvyl_games.csv
```

The exported CSV contains one canonical row per game with normalized team names, dates, scores, game status, and source metadata.

## How to Run the Dashboard Locally

After generating the processed CSV outputs, run:

```bash
streamlit run app/streamlit_app.py
```

The dashboard reads existing files from `data/processed/` and shows model summary metrics, power rankings, matchup predictions, team details, and backtest results.

## Season-aware refresh and rollover

The GitHub Actions workflow in `.github/workflows/refresh-data.yml` targets
the current America/New_York calendar year. Automatic refreshes are scheduled
at 7 AM, 11 AM, 3 PM, 7 PM and 11 PM Eastern during March–June only, with
daylight-saving adjustment. Manual dispatch is available year-round for both
leagues or an individual U12/U14 league, including a read-only readiness check.
Enabling a previously disabled workflow remains a manual release decision.

The refresh job runs U12 Boys and U14 Boys independently in one checkout.
Only the 26 verified model CSVs, current season inventory, and rollover
archives from a successful league are staged. Its prospective monitor is
also independent; monitor failures do not block publication of verified
model tables, and incomplete monitor files are never staged. A failed
league's previous published files remain untouched even if its subprocess
partially wrote local files. A single serialized commit/push publishes
successful scopes before the workflow reports genuine failures. A season
that is not yet published is a clean no-op, not a failed job.

Before overwriting any dashboard data, the verified refresh:

1. Discovers the selected public CVYL U12 Boys or U14 Boys divisions and their actual standings
   team lists (not miscellaneous navigation links or the prior season's URLs).
2. Checks that the roster reaches at least 75% of the last known roster
   (36 of 47 U12 teams and 35 of 46 U14 teams for 2027), with an explicitly reviewed
   `--min-season-teams` override for a genuinely smaller league.
3. Verifies each team Games page's explicit season label and team identity.
   Crossbar games only show month/day, so merely changing the configured
   year would risk relabeling old scores. Future-dated final scores are
   also rejected.
4. Requires at least one valid current-season scheduled or completed game.
   Missing or mixed-season pages are a successful no-op before the target
   season has published; after that, missing/current-season invalid data
   raises an error. Completed current-season matchups cannot silently disappear,
   and the pipeline refuses a rollback to an older season. Once at least
   20 matchups are published, losing more than 25% of the schedule also
   blocks the refresh pending review.
5. Saves the previous dashboard's completed games as a separate immutable
   `data/history/cvyl_completed_games_<year>_dashboard_rollover.csv` before
   replacing dashboard data. Existing snapshots and the recovered regular-season
   archive are never overwritten. A season-specific `config/seasons/<year>.yml`
   inventory retains official team URLs and division memberships; comparison
   to the previous inventory reports team additions, removals/renames, and
   verifiable division changes.
6. Refreshes only that season's canonical and V4 modeling tables. The shadow
   monitor and commit/push paths are scoped to that league, only after a
   verified successful refresh.

Read-only preseason readiness check for both leagues:

```bash
python -m cvyl_scraper.refresh_workflow --season 2027 --check-only
```

Add `--age-group u12` or `--age-group u14` for a single league. The
workflow runner defaults to no Git staging for local use; GitHub Actions
explicitly requests `--stage-for-publish`.

Run the verified refresh locally when ready (writes the normal dashboard outputs):

```bash
python -m cvyl_scraper.cli --refresh-season 2027 \
  --config config/discovered_sources.yml --team-aliases config/team_aliases.yml
```

The legacy `--config` path without `--refresh-season` remains available for
historical/offline use. It is not the automated production path. The
existing `config/discovered_sources.yml` is retained only as the initial
roster reference; the verified path does not scrape its old team URLs.

The verified path has been tested offline using representative Crossbar
HTML, including a stale 2026 league, mixed years, an incomplete roster, no
schedule, schedule-only rollover, immutable archival, and missing completed
results. A real 2027 season cannot be declared ready until its official
pages publish and pass the checks. Streamlit layout and file names are unchanged.

## Known Limitations

- Predictions and rankings are based only on scores currently reported on CVYL.org.
- Some recent games may be missing if scores have not been posted yet.
- Team identity depends on the canonical names and any explicit aliases configured locally.
- The matchup projection uses simple ELO, scoring averages, SOS, and backtest outputs; it is not a machine learning model.

## Output Columns

```text
game_date, game_time, season, division, home_team, away_team,
home_score, away_score, status, source_name, source_url, game_id
```

`status` is either:

- `completed`: both scores are available
- `scheduled`: scores are missing

Mirrored duplicate rows are collapsed by a stable game key based on date, teams, division, season, and available score/status information.

### Serving model selection (2027)

The shared `config/model_policy.yml` controls matchup and tournament win
probabilities and projected scores. On December 19, 2026, the owner approved
Adaptive V5 as the local 2027 opening-day champion after retrospective transfer
validation across 428 U12/U14 games. The current score formula is unchanged.
These are the selected release settings (not a production deployment):

```yaml
probability_model: adaptive_v5       # rollback: power_v4
score_model: current_formula # challenger: ridge_light_margin_current_total
```

Adaptive V5 consumes the same V4 team ratings, so league ranks are unchanged.
It uses the frozen V5 probability conversion for observed teams and the frozen
cautious rule for an unrated opponent. The score challenger improves the
projected separation while preserving the current-formula total; it does not
change the win probabilities. Tournament simulations rerun if the selected
probability model changes; score selection affects matchup previews only.
The historical V4 dashboard metrics remain V4 metrics. No monitor decision
automatically modifies the serving configuration. Locked V4 and Adaptive V5
forecasts remain independent; the 20-game checkpoint now reviews retention
and the 40-game/two-settled-week gate advises retain_v5 or rollback_review.
See `modeling_lab/outputs/2027_model_promotion_decision.md`.

### Independent U14 backend

The verified 2026 U14 regular-season archive has 207 completed games, with
46 teams represented. Rebuild the full set of 26 model CSVs without scraping:

```bash
python -m cvyl_scraper.cli --age-group u14 \
  --canonical-input data/history/u14/cvyl_completed_games_2026_recovered_regular_season.csv \
  --model-season 2026
```

The U14 scope writes only under `data/processed/u14/`, uses
`config/team_aliases_u14.yml`, and has a verified 46-team reference roster
in `config/seasons/u14/2026.yml` and `config/discovered_sources_u14.yml`.
Rollover archives are confined to `data/history/u14/`. U12 retains its
original directories/CLI defaults. U14 paths are fixed deliberately; mixed age
inputs and attempts to redirect U14 into U12 paths are rejected.

For a read-only readiness check when 2027 schedules are posted:

```bash
python -m cvyl_scraper.cli --age-group u14 --refresh-season 2027 --season-check-only
```

Remove `--season-check-only` only when ready to replace the **local U14**
model tables; stale seasons and conflicting U14 source reports fail closed,
with the current tables retained. Verified U14 refreshes exclude opponents
outside the discovered roster and explicit non-league events. A scoreless
duplicate report cannot override a final score.

To predict a U14 matchup with the selected Adaptive V5 policy:

```bash
python -m cvyl_scraper.cli --age-group u14 \
  --predict-team-a "West Hartford 14U Gold" \
  --predict-team-b "Simsbury 14U A"
```

The example `config/competitions/u14/2026_u14_hypothetical_top8.yml` is a
synthetic tournament seeded by the historical U14 ratings, not an official
league playoff bracket. The shared simulator can use the U14 tables directly.
The Streamlit sidebar age-group selector defaults to U12 and switches all
pages to the independent U14 tables, including historical snapshots, ratings,
model validation, and the tournament simulator. Saved U14 brackets live in
`config/competitions/u14/`. Simulation results and recorded winners are
isolated by age group in each session; unsaved widget selections may reset
when switching leagues. Shared club branding is unchanged. Missing U14 data
never falls back to U12. U14 currently displays verified 2026 season data.
The dual-league refresh workflow and prospective shadow monitors are
implemented locally. U14 shadow results live under
`data/shadow/u14/<season>/<policy>/`, independently of the original U12
ledger. Production deployment and workflow activation are subsequent release
tasks. Do not mix the U14 model tables into U12 or treat the historical
backtest as a locked forecast.

The release allowlist in `.gitignore` includes all 26 required model CSVs
for each league; raw/scratch outputs stay ignored. Both leagues start with the verified 2026 regular-season archive: 221 U12
and 207 U14 completed games. The former U12 production snapshot contained
league-name placeholder teams and reciprocal duplicates; every source row
is preserved and traced in the historical recovery audit. June-window
results remain separate from regular-season ratings.
The dashboard displays the actual data season for the selected league.
A verified schedule-only rollover shows the schedule and unavailable
live-season performance metrics rather than implying a scraper failure or
zero measured error. When Adaptive V5 is active, the home page displays its
verified league-specific 2026 historical replay (explicitly labeled as
historical), then uses the current season's locked pregame forecast metrics
as soon as eligible results are published. The caption identifies the
season and the matched-game count, so an early partial sample is not mistaken
for a complete season. Model Insights compares Adaptive V5 and its V4
serving baseline on the same replay or prospective sample, and keeps the
legacy V4/V3 backtests separately labeled. The serving policy, underlying
ratings, projected-score formula, and monitor are unchanged.

See `modeling_lab/outputs/2027_release_qa_report.md` for the release
validation and production deployment checklist.
