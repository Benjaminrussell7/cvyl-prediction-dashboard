# Modeling Lab

Purpose:
Experimental modeling work separated from the production prediction pipeline.

This directory is intended for:
- controlled modeling experiments
- rolling backtests
- alternative ranking systems
- feature engineering research
- calibration testing
- exploratory predictive ideas

Production code and UI should not depend directly on experiments in this folder until a variant is formally promoted.

## Experiments

### 2027 shadow monitor

Runs the frozen Power V5, adaptive V5, faster-learning, weak-prior, and
ridge-margin score candidates side by side. It tracks season and Monday-based
weekly metrics, early-season subsets, matched coverage, and conservative
promotion-review gates for each candidate.

```bash
python modeling_lab/run_shadow_monitor.py --season 2026 --replay --as-of 2026-05-18
```

This historical replay is diagnostic only; it cannot qualify a challenger for
promotion. The monitor distinguishes the dashboard V4 neutral-odds rule
for missing ratings from the zero-rating research baseline.

```bash
python modeling_lab/run_shadow_monitor.py --age-group u12 --season 2027 --capture
python modeling_lab/run_shadow_monitor.py --age-group u14 --season 2027 --capture
```

Live capture is restricted to the actual local calendar date in the target
season and writes an immutable, next-day-or-later forecast snapshot. Subsequent
refreshes that day do not replace it. Evaluation joins exact canonical game
identities and selects the latest pregame snapshot. Score reviews use only
games for which both teams had recorded results. See `data/shadow/README.md`.

The dual-league data-refresh workflow calls each monitor after its own
successful verified refresh in 2027, skips missing seasons, and leaves
publication of verified game/model data independent of monitoring failures.
The U12 and U14 ledgers, scored results, review gates, and reports are separate;
a live capture must read the selected league's processed canonical games
and write only to that league's season/policy ledger. The shared serving
configuration is unchanged by either monitor. The job updates rolling weekly
reports on each refresh instead of introducing a separate schedule. The review gate
provides an initial advisory review after 20 matched completed games and
requires >=80% prospective coverage, >=40 matched games over two settled game weeks
(50 over three weeks for early/prior-specific challengers), >=3% primary-error
reduction, recent-week improvements, and metric-specific guardrails.
No promotion occurs automatically; the thresholds are operational criteria,
not statistical confidence bounds. Adaptive V5 and the frozen score challenger
are selected independently in `config/model_policy.yml`; the monitor always
compares both against the original baselines, regardless of serving selection.

### Projected score challenger

Replay the current offense/defense average alongside regularized
opponent-adjusted attack and concession ratings and Power v4-based
margin alternatives. All score predictions use strictly earlier complete dates.
The current-formula benchmark exactly matches production for observed teams;
the lab extends it using the prior league mean for unseen teams (six goals
per team before any games). Errors are assessed separately for per-team
goals, game margin, and total goals. The development gate requires improved
per-team error without worsening margin or total error.

```bash
python modeling_lab/run_score_projection_experiment.py --season 2026
```

Based on the initial development comparison, follow-up candidates preserved
the existing total-goals estimate and replaced the projected margin. The
selected lightweight ridge-margin challenger improved later-game per-team
MAE and margin MAE with no total-goals degradation. Its ridge penalty is
frozen at 1.5; the next-season shadow does not reselect a candidate.
This was one partial historical season, not independent prospective validation.

```bash
python modeling_lab/run_score_projection_experiment.py --season 2027 --shadow --as-of 2027-04-01
```

The optional dated forecast file predicts scheduled matchups using only
completed results strictly before its cutoff. Score direction can still
disagree with V4's favorite; the shadow report measures agreement explicitly.
Win probabilities, production score code, and the Streamlit UI remain unchanged.

### Early-season cold-start study

Replay predictions on strictly earlier dates, with separate buckets for an
unseen team, 1–2 prior games, 3–4 prior games, and five or more prior games.
Compare the current Power v4, frozen Power v5, neutral baseline, cautious
probabilities, faster current-season learning, and adaptive v5. The adaptive
v5 rule was formulated after viewing the 2026 results; treat it as a shadow
candidate, not an independently validated result.

```bash
python modeling_lab/run_cold_start_experiment.py --season 2026
```

The available 2026 data is preserved in `data/history/`. When 2027 games
arrive, this experiment automatically looks for the immediately preceding
season's verified recovered regular-season archive when available, then
falls back to embedded historical games, the automatic dashboard rollover archive,
or the original snapshot. An explicit
`--prior-games` path overrides the default. See `data/history/README.md` for
the 2026 recovery and audit trail.
The separate weak-prior variant matches exact normalized team names and
division, requires at least three previous-season games, and retains at
most 20% of the old rating (capped at one rating unit). It fades completely
after five current-season games. No prior is not equivalent to a measured
carryover benefit.

```bash
python modeling_lab/run_cold_start_experiment.py --season 2027 --as-of 2027-04-01
```

The optional dated forecast file covers scheduled games on or after the
cutoff and uses only completed games strictly before that date. The
retrospective report scores completed games separately. Freeze the candidate
rules ahead of the season and compare on genuinely new results: none of these
variants is wired into production or the dashboard.

### Power v5 Challenger

Runs a whole-date rolling replay of Power v4 ratings, then selects probability
calibration and margin scaling on approximately the first two-thirds of the
season. The final third evaluates only the selected candidate and champion.

```bash
python modeling_lab/run_power_v5_challenger.py --season 2026
```

The 2026 experiment selected logistic scale 2.0, a 90% probability cap, and
1.5x margin scaling. These parameters are frozen for future-season shadow
evaluation, which requires no calibration fitting or Streamlit changes:

```bash
python modeling_lab/run_power_v5_challenger.py --season 2027 --shadow
```

The shadow generates separate predictions and comparison summaries in
`modeling_lab/outputs/`. Power v4 remains the production engine. The historical
holdout is not an independent season because earlier research informed the
candidate hypotheses; promotion requires new-season evidence.

### Hidden Tiering Experiment

Goal:
Evaluate whether hidden league segmentation and weak schedule graph connectivity were causing inflated rankings for isolated teams without using tournament data.

Motivation:
Some teams appeared overrated despite weaker competitive ecosystems, while battle-tested teams may have appeared underrated due to stronger schedules and ecosystem overlap.

Approach:
Tested:
- blowout margin caps
- schedule connectivity adjustments
- combined variants

Connectivity was intentionally designed differently from SOS by measuring exposure to the strongest portion of the schedule graph.

Result:
The connectivity adjustment improved perceived ranking realism for some teams, including RHAM and Westfield, but worsened predictive backtest performance.

Baseline Power v3 remained superior on:
- Brier score
- log loss
- margin MAE

Decision:
Do not promote any hidden tiering variants into production at this time.

Key takeaway:
The hidden connectivity phenomenon appears real, but the current implementation over-corrected and reduced predictive calibration.

### U14 transfer validation (2026)

The 2026 U14 archive is independently recovered and reconciled under
`data/history/u14/`. Whole-date retrospective forecasts from the frozen
U12-selected challenger formulas are in `outputs/u14_2026/`. Over 207
regular-season games, Adaptive V5 reduced Brier error from 0.1877 to 0.1766
(5.9%) and improved expected winner accuracy from 69.9% to 74.0%. Across
174 games with both teams previously observed, the score challenger reduced
per-team goal MAE from 2.871 to 2.492 (13.2%), while preserving total-goal MAE.
This is cross-age-group retrospective evidence, not a prospective
promotion decision. Freeze the same model formulas; review U12 and U14
prospectively against separate locked forecasts in 2027.

### Approved 2027 probability champion

On December 19, 2026 the owner explicitly approved Adaptive V5 as the local
2027 opening-day probability model following the U14 transfer validation.
See `outputs/2027_model_promotion_decision.md`. The existing current-formula
score model stays active. Both frozen probability forecasts continue to be
captured; review policy 2027-review-r3 interprets the same prospective evidence
as retention or manual rollback review. Retrospective files are unchanged and
do not count as locked evidence.
