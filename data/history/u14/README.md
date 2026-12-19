# U14 Boys historical archive — 2026

Captured December 19, 2026 from the official CVYL Boys league page, its
eight U14 standings divisions and their 46 distinct team Games pages.
Every team page was checked for the 2026 BOYS season label and team identity.

- `recovery_2026/source_pages.csv`: all 46 team URLs, standings divisions
  and capture times.
- `recovery_2026/source_observations.csv`: 485 game entries, including 459
  final-score observations (reciprocal observations are not unique games).
- `cvyl_completed_games_2026_recovered_regular_season.csv`: 207 unique
  completed games, April 4 through May 31; all 46 teams represented.
  206 games have reciprocal final reports; one has a single final report.
- `cvyl_completed_games_2026_recovered_postseason_window.csv`: 13 completed
  June 1–4 results separated from model development. June date alone does
  not confirm playoff status.
- `recovery_2026/reconciliation_audit.csv`: every matchup disposition,
  date/teams, score evidence, event markers and source links.

This is the best available verified archive, not proof that all games played
are present. No score was inferred. Eighteen distinct entries with reported
final scores remain excluded or quarantined: seventeen with unresolved or
out-of-division opponent identities and one June 2 result with conflicting
home/away reports. Scoreless entries are kept in the evidence, not training
data. Only the Berlin and Amherst shorthand aliases had sufficient reciprocal
U14 evidence for mapping; these are isolated in `config/team_aliases_u14.yml`.
Do not use U12 aliases to resolve U14 opponents. Treat explicit non-league
events as exclusions and ambiguous repeated same-day games as quarantined.

The responsive Crossbar schedule markup uses `col-2` in place of the legacy
`col-xs-2`; the production parser now recognizes both without any change to
the canonical identifier algorithm.

## Reproduce offline

The source observations are preserved. Reconstruct the canonical CSVs and
run the frozen U12 models against U14, without refitting challenger settings:

```sh
python modeling_lab/recover_u14_archive.py
python modeling_lab/run_shadow_monitor.py \
  --games data/history/u14/cvyl_completed_games_2026_recovered_regular_season.csv \
  --season 2026 --as-of 2026-06-01 --replay \
  --output-dir modeling_lab/outputs/u14_2026
```

All results are retrospective. No automatic promotion, live U14 dashboard
outputs or refresh workflow activation. The prospective monitor defaults to a
separate U14 ledger path (`data/shadow/u14/`) and the prior archive loader
requires the same age group. The shared season discovery supports U14 on
request; the current live U12 entry point and dashboard paths are unchanged.
