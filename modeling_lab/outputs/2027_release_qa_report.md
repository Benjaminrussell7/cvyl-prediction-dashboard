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
