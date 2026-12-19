# 2027 release readiness — local QA, December 19, 2026

**Result:** local end-to-end QA passed; production publication and verification
are still pending. No Git commits, pushes, production deploys, or workflow
activation were performed during QA.

## Release contents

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
other. The real 2027 site and cloud runtime have not been verified; these
synthetic QA games are not prospective evidence.

## Remaining production checklist (not yet run)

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

Existing Streamlit `use_container_width` deprecation warnings are non-blocking
in the tested local version; the cloud deployment and its Python/dependency
versions still require a live smoke check.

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

The owner must commit the reviewed reconciliation and merge the exact
remote tip, keeping the release tree because it intentionally supersedes
all remote-only generated CSV changes. A normal fast-forward push to
`main` must be refused if a newer, unreviewed remote tip appears. There
is no need to force push or drop the October commit history. The live
Streamlit branch/configuration and production runtime are still
unverified; deployment is pending owner Git operations.
