# Prospective shadow forecast ledger

This is separate from the dashboard's processed data. No dashboard reads
this directory, and there are no prospective 2027 forecasts until a live
2027 refresh produces them.

The monitor writes season- and policy-specific dated CSV snapshots under
`<season>/<policy>/snapshots/` for U12 and
`u14/<season>/<policy>/snapshots/` for U14. Each league uses its own canonical
processed games and previous-season archives; ledgers and review coverage
are never pooled. Cross-league/season ledger files are rejected before
capture. Each file is created once, using the real
capture date in Eastern time. Only scheduled games on later calendar dates
are included; results on the capture date itself are excluded from rating
inputs. Never edit, replace or retrospectively populate these snapshots.
If a scoring/probability formula or its fixed parameters change, bump the
policy version and start a new ledger; do not pool snapshots of different
policies for promotion review.

The monitor uses the most recent locked pregame forecast for an exact
canonical game identity. Weekly metrics, scored-game and review CSVs, and
the latest Markdown report are regenerated as results become available.
Reports measure coverage of *recorded* completed games, not whether the
league has supplied every result.

Retrospective replays are written to `modeling_lab/outputs/` instead, and
cannot qualify a model for promotion. All review decisions are advisory.

Review policy 2027-review-r2: a 20-matched-game advisory checkpoint for V5,
Adaptive V5 and the score challenger includes completed results from the
unfinished week. Promotion review requires 40 matched games across two
settled game weeks (Monday through Sunday), at least 80% coverage, no identity
mismatches, and the existing improvement and stability guardrails.
Score evidence counts only games with both teams previously observed.
Early/prior-specific research challengers retain their 50-game / three-week
requirements. Forecast formulas and ledger version 2027-r1 are unchanged.

Review policy 2027-review-r3: the owner selected Adaptive V5 as the local 2027
champion on December 19, 2026. Frozen snapshot policy 2027-r1 and the comparison
baseline are unchanged. When serving Adaptive V5, the 20-game checkpoint is an
`initial_retention_review`; the 40-game/two-settled-week review recommends
`retain_v5` or `rollback_review` against V4. Data quality/coverage blocks
still apply. No monitor decision modifies serving configuration. The score
challenger remains independent and unpromoted.

The dual-league GitHub Actions workflow stages a monitor's ledger and latest
reports only if that monitor finishes successfully. A monitoring failure
does not block verified model table publication for either age group.
Not-ready seasons are skipped; real refresh or monitoring failures are
surfaced in the job summary after the successful scopes have been committed.
No prospective forecast has been created for a real 2027 game yet.
