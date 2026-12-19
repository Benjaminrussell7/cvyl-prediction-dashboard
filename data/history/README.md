# Historical completed-game snapshots

`cvyl_completed_games_2026_snapshot.csv` preserves the 156 completed canonical
U12 Boys game rows from the checked-out 2026 dashboard dataset. Its observed
game dates are April 4 through May 17, 2026. The source also contained 80
scheduled games without scores; those were excluded. This is the available
snapshot, **not a verified complete end-of-season archive**.

The snapshot is a separate modeling-lab input, not the live processed
dashboard table. Preserve game IDs, season and division columns. Do not
replace a historical snapshot silently when refreshing the current season.
Use a separately named, explicitly verified historical file if more complete
results are recovered.

## Recovered 2026 season (December 19, 2026)

A fresh review of the public CVYL Games pages for all 47 configured U12 Boys
teams recovered final scores through the end of May and into June. The
original 156-game snapshot above remains unchanged.

- `cvyl_completed_games_2026_recovered_regular_season.csv`: **221** verified
  regular-season completed games, April 4–May 31; includes **70 newly verified
  games** (59 dated after May 17), one corrected result, and removes duplicate
  or unverified archive entries. 46 of 47 configured teams appear; Amherst's
  team page reported no games and no opponent reported an Amherst result.
- `cvyl_completed_games_2026_recovered_postseason_window.csv`: **12** verified
  U12 results June 1–6. Two are explicitly labeled playoff by the source;
  the other ten are in the postseason window but without explicit playoff
  labels. They are not included in the regular-season evaluation or default
  prior. The June 3 RHAM 6–3 West Hartford Green result is explicitly labeled
  playoff on RHAM's page.
- `recovery_2026/source_pages.csv`: source URLs and counts for all 47 checked
  pages. `source_observations.csv`: 488 dated team-page entries including
  466 final-score observations (not unique games); scoreless entries remain
  evidence only.
- `recovery_2026/reconciliation_audit.csv`: one row per date/matchup with
  disposition, original and recovered game IDs, score evidence, source URLs,
  postseason classification and any uncertainty. Score strings are in
  team_a/team_b order.

### Reconciliation policy and limitations

The original input is a point-in-time backup, not ground truth. The recovery
deduplicates reciprocal and shorthand reports by date and team identity.
Existing game IDs are retained for unambiguous matches to the archived canonical
team pair (151 IDs preserved); new games use the existing deterministic canonical
ID generator. No changes were made to global alias configuration or the live
canonical ID algorithm. Home/away discrepancies with matching scores use
exact-name official reports in preference to shorthand; one case where both
exact-name reports disagree retains the archived orientation.

Both official team pages give May 5 West Hartford White 4–7 Wethersfield B,
correcting the snapshot's 10–6. Somers Red/Suffield White had redundant shorthand
and exact-name records on May 7, so the matching result is represented once.
The April 15 Granby/Somers result has ambiguous identity and conflicting
reported scores (1–7 vs 1–8); both old entries are quarantined. A Granby/Suffield
Juniors 1 Blue result was excluded because the exact U12 team identity could
not be independently verified. The Belchertown/Berkshire game is labeled
practice, not league. Out-of-age-group and ambiguous tournament games are
excluded. Eight distinct pre-June entries still lacked a final report.
The audit lists those alongside the excluded and quarantined entries.

The regular-season/postseason-window distinction uses June 1 as the boundary
based on the league's May 29 playoff announcement; unlabeled June games
are not represented as confirmed playoffs. Regular-season games without
scores may have been canceled, rescheduled, or never reported. This is a
verified **best-available archive**, not proof that every game played was
reported.

Reproduce the archive locally (does not access the network or overwrite
the dashboard's processed data):

```bash
python modeling_lab/recover_2026_archive.py
python modeling_lab/run_shadow_monitor.py \
  --games data/history/cvyl_completed_games_2026_recovered_regular_season.csv \
  --season 2026 --as-of 2026-06-01 --replay \
  --output-dir modeling_lab/outputs/recovered_2026
```

The cold-start experiment and shadow monitor prefer the verified recovered
regular-season archive for the preceding season when available. An explicit
`--prior-games` override still takes precedence; the original snapshot is a
fallback. The retrospective replay does not qualify as prospective
validation or automatically promote any model.

## Future automatic rollover archives

A verified new-season refresh creates an additional
`cvyl_completed_games_<year>_dashboard_rollover.csv` from the departing
dashboard's completed rows, if any. The file is created once (a changed
existing file blocks the refresh), not overwritten. This operational archive
does not classify postseason matches or repair missing results; prefer a
verified recovered regular-season archive where one exists. The prior-season
research loader uses embedded prior-season data before the operational
rollover fallback, and then the original snapshot. It never mixes seasons into
the current ratings.

## U14 expansion

The independently recovered U14 Boys archive is under [u14/](u14/README.md).
It contains 207 verified 2026 regular-season games across 46 teams plus 13
June-window results. Do not combine U12 and U14 records when modeling or
selecting previous-season inputs.
