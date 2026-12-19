# 2027 release QA — December 19, 2026

**Result.** Local end-to-end QA and the production smoke test passed for U12
and U14. The dashboard metrics correction and the Model Insights reload fix
are live. The 2027 source readiness check returned `not_ready` for both
leagues, and the scheduled refresh workflow remains disabled.

## Initial release candidate

- Shared serving policy: Adaptive V5 win probabilities, unchanged current
  score projection. Power V4 remains a manual probability rollback option.
- U12: existing 2026 dashboard snapshot, 156 completed games and 50 rated
  teams. The recovered regular-season archive (221 games) remains separate.
- U14: verified 2026 regular-season archive, 207 completed games and 46 rated
  teams. The hypothetical tournament is a test bracket, not an official result.
- All 26 model CSVs per league (52 total) are present and eligible for Git
  staging. The release allowlist excludes unrelated raw/scratch outputs.
  U12's previously missing reliability table was rebuilt along with the V4
  comparison schema from the same canonical games; its backtest summary
  metrics and serving ratings are unchanged.
- Age-group selector defaults to U12; all pages, caches, saved tournament
  state and forecast ledgers are scoped to the selected league.

## Clean-copy verification

A disposable directory was populated only with files returned by
`git ls-files --cached --others --exclude-standard`. All tests passed with
Python 3.14.4, pandas 3.0.3 and Streamlit 1.57.0.

| Scenario | Automated tests | Five-page smoke test per league |
| --- | ---: | --- |
| Release 2026 snapshot | 415 passed | Passed |
| Synthetic 2027 schedule-only rollover | 415 passed | Passed |
| Synthetic 2027 first scores (including a U12 tie) | 415 passed | Passed |

The synthetic games and rollover files were written only in disposable
copies. The original 2026 dashboard tables and archived scores remain intact.
The schedule-only home page now displays upcoming fixtures and unavailable
performance metrics rather than placeholder zeros or a false missing-data warning.
Both age groups show their actual data season.

On the 2026 clean copy, each league's matchup selector, team details, rankings,
model comparison, and 1,000-run tournament simulation ran without exceptions.
Each test bracket contained eight teams and seven matchups; championship
probabilities summed to 100%, and all playable matchup probabilities matched
the shared serving engine. Separate smoke checks used West Hartford Green
vs. RHAM (U12) and West Hartford Gold vs. Simsbury (U14).

The regression suite includes independent refresh publication, stale/missing
season handling, actual isolated Git staging, immutable pregame forecast
snapshots and league-specific scoring/retention reviews. Neither league's
failure can publish its incomplete files or block verified data from the
other. These local scenarios used synthetic 2027 games. The live verification
below covers the 2026 historical data served by Streamlit.

## Production checklist from initial local QA

The status at publication is recorded under Live production verification.

1. Confirm the Streamlit Cloud app's configured repository, branch and entry
   point; the local working branch is `promote-power-v4`. Cached
   `origin/main` was an ancestor of the local branch at QA time, not proof of
   the current remote branch state.
2. Review the release diff; stage all required code, policy/config, both sets
   of model tables, and historical archives. Commit a release checkpoint
   before pushing/merging into the verified production branch.
3. Verify the live app loads U12 by default, switches to U14, and renders
   all pages with accurate season labels and the expected completed-game
   counts. Compare sample probabilities and tournament results to local QA.
4. Keep off-season automated refresh inactive until approved. When official
   schedules are posted, dispatch the read-only readiness check, then enable
   the March–June schedule (7/11 AM, 3/7/11 PM Eastern) and verify the first
   successful publication and per-league monitor report. Genuine failures
   are surfaced after publication of any healthy league.
5. Keep V4 available for a separately approved rollback through the model
   policy. Never automatically promote or roll back based on retrospective
   results or synthetic QA.

Existing Streamlit `use_container_width` deprecation warnings were
non-blocking in the tested local version.

## Post-checkpoint production reconciliation — December 19, 2026

After the owner committed checkpoint `c667db7` and fetched, the remote
`main` tip was `ff25906` (October 6, 2026). The branches diverged at
`b6c2334`; **the entire remote-only net diff consists of 21 generated
U12 CSVs**, with no remote-only code or configuration changes. All 21
files are replaced by the reconciled rebuild. Every legacy production
canonical row contains the league name as a team, and the 461 scored rows
are not 461 independent matches. The original 483-row CSV is archived
byte-for-byte (SHA-256
`adc53dbda346ec07262519120c90c8092f418b8fad9b16802a7aba2c63e8509b`).
Every row matches a captured source-page observation, and the checked-in
crosswalk links it to its recovery disposition. See
`data/history/README.md` for details.

The verified regular-season datasets now serve **221 U12 games across
46 rated teams** and **207 U14 games across 46 rated teams**. All 26 U12
tables were rebuilt offline in a clean exported checkpoint and checked
against the recovered canonical archive before copying to the release
tree. The June-window games (12 U12 and 13 U14), prior snapshots and
unvalidated October production snapshot remain separately archived.

Revalidation in the clean exported checkpoint: **416 automated tests
passed** (including the new production-row trace regression). All five
Streamlit pages and a tournament simulation ran without exceptions for
each age group. The earlier synthetic 2027 QA remains valid for the
unchanged serving code; these final smoke checks use the updated 2026 U12
tables. No UI or model-policy code was changed during this reconciliation.

The reconciled release reached `main` at `8417b6c`, before the two dashboard
commits below.

## Live production verification — December 19, 2026

Both commits were pushed to `main` and their changes were observed on the
[live CVYL dashboard](https://cvyl-prediction-dashboard.streamlit.app/).

| Commit | Change |
| --- | --- |
| `850c5bf1b1c4fa18cc384db7dda43fd7091e179d` | Correct Adaptive V5 dashboard metrics |
| `a76073131674745d7df93adeb953f23060cb2a78` | Keep Model Insights current after Streamlit reloads |

The first deployment showed the correct Home metrics and exposed a
`TypeError` on Model Insights. Local testing reproduced the error with a
cached pre-update dashboard module. The follow-up fix passed all 422 local
tests, including reload regression checks for both leagues. Both leagues
then rendered successfully on [live Model Insights](https://cvyl-prediction-dashboard.streamlit.app/Model_Insights).

The dashboard opened in U12 by default and switched to U14. Home showed
Adaptive V5 accuracy and Brier score for each league. Model Insights showed
Adaptive V5 and its Power V4 baseline on the same 2026 historical replay.
Both pages identified the sample as historical.

| League | Replay games | Adaptive V5 accuracy | V5 Brier | Power V4 accuracy | V4 Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| U12 | 221 | 74.5% | 0.170 | 73.6% | 0.184 |
| U14 | 207 | 74.0% | 0.177 | 69.9% | 0.188 |

| Live smoke check | U12 | U14 |
| --- | --- | --- |
| Home and Matchup Predictor | Passed. Selecting Belchertown 12U against Agawam 12U updated win probabilities to 45.6% Agawam and 54.4% Belchertown, with projected goals of 6.3 and 7.1. | Passed. Selecting Avon 14U against Agawam 14U updated win probabilities to 47.7% Agawam and 52.3% Avon, with projected goals of 8.3 and 5.8. |
| Team Deep Dive | Passed. Agawam 12U profile, trends, and recent results rendered. | Passed. Agawam 14U profile, trends, and recent results rendered. |
| Rankings & Ratings | Passed. Rankings table and rating charts rendered for U12. | Passed. Rankings table and rating charts rendered for U14. |
| Model Insights | Passed. The 221-game V5/V4 comparison rendered after the fix. | Passed. The 207-game V5/V4 comparison rendered after the fix. |
| Tournament Simulator | Passed. The saved eight-team U12 playoff example ran and displayed championship odds. | Passed. The saved eight-team hypothetical U14 bracket ran and displayed championship odds. |

## 2027 scheduled refresh readiness

The local read-only check used both leagues.

```bash
python -m cvyl_scraper.refresh_workflow --season 2027 --age-group both --check-only
```

| League | Result | First team page checked | Season label found | Season label required |
| --- | --- | --- | --- | --- |
| U12 Boys | `not_ready` | [Agawam 12U Games](https://www.cvyl.org/team/225891/games) | 2026 | 2027 BOYS |
| U14 Boys | `not_ready` | [Agawam 14U Games](https://www.cvyl.org/team/225839/games) | 2026 | 2027 BOYS |

Both leagues cleared initial roster discovery and met the minimum team
counts of 36 for U12 and 35 for U14. The validator stopped each league at
its first season-label mismatch, so the 2027 fixtures are still unverified.
Before enabling scheduled refresh, rerun the check once the official team
pages carry explicit 2027 BOYS labels and each league has at least one valid
2027 fixture.

GitHub Actions reports the refresh workflow as manually disabled. The local
check wrote no season data and triggered no GitHub workflow run.

## Live matchup predictor wording — December 19, 2026

Commit `8d5eb83edf4a7245c395257b513f3a933503a8a1` reached `main`. All 427
local tests passed. Both leagues showed **Adaptive V5 win odds** and
**Estimated goals by team** on the
[live dashboard](https://cvyl-prediction-dashboard.streamlit.app/).

| League | Teams in display order | Win odds | Estimated goals | Live disagreement note |
| --- | --- | --- | --- | --- |
| U12 | Agawam 12U, Avon 12U | 30.1%, 69.9% | 5.6, 7.6 | Hidden. Both forecasts favored Avon. |
| U12 | Agawam 12U, Ellington 12U | 42.7%, 57.3% | 7.1, 6.8 | Shown. Adaptive V5 favored Ellington and the goal estimates gave Agawam more goals. |
| U14 | Agawam 14U, Amherst 14U | 31.9%, 68.1% | 6.7, 7.0 | Hidden. Both forecasts favored Amherst. |
| U14 | Agawam 14U, Avon 14U | 47.7%, 52.3% | 8.3, 5.8 | Shown. Adaptive V5 favored Avon and the goal estimates gave Agawam more goals. |

GitHub confirmed the refresh workflow was still manually disabled after the
wording update was pushed.

## Team-level volatility review — December 19, 2026

The retrospective review used the frozen 2026 replays of 221 U12 games and
207 U14 games. The win-odds analysis compared Adaptive V5 Brier error above
the amount expected from each forecast, excluding ties. The score analysis
measured absolute misses in the projected scoring margin, using games where
both teams had prior results (186 U12 and 174 U14). The team comparison kept
each game's two opponents together, shuffled errors within week and
favorite-odds groups, and evaluated teams with at least eight eligible games.
[U12 replay](recovered_2026/shadow_monitor_2026_replay_scored_games.csv) ·
[U14 replay](u14_2026/shadow_monitor_2026_replay_scored_games.csv)

- **U12.** Score-margin errors clustered by team in the replay. The pattern
  held after capping the largest misses and when grouping by projected spread
  instead of win odds.
- **U14.** Score-margin clustering was weaker and varied with how comparable
  games were grouped and how large misses were treated. Wethersfield 14U Navy
  had the largest adjusted margin errors among eligible teams.
- **Win probabilities.** Adaptive V5 errors showed no clear team-level
  clustering in either league.

| League | Team | Eligible score games | Mean absolute margin error | League mean |
| --- | --- | ---: | ---: | ---: |
| U12 | South Windsor 12U | 9 | 7.1 goals | 4.1 goals |
| U12 | Somers 12U White | 8 | 7.0 goals | 4.1 goals |
| U12 | Westfield 12U Red | 9 | 6.4 goals | 4.1 goals |
| U14 | Wethersfield 14U Navy | 9 | 8.2 goals | 4.9 goals |

Westfield 12U Red beat its projected margin by 5.7 goals on average,
indicating a directional miss in this replay. **Wethersfield 14U Navy** is
the watchlist candidate for volatility. Its actual margin landed above and
below the projection, and its average absolute miss was still 7.6 goals
after removing its largest miss. The nine-game sample supports prospective
monitoring of this pattern.

The serving policy continues to use Adaptive V5 and the current score
formula. The GitHub refresh workflow remains manually disabled.
