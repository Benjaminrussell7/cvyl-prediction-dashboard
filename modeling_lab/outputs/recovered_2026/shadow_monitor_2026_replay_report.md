# 2026 model monitor — retrospective

- Review cutoff: 2026-06-01 (completed dates strictly before this date).
- Frozen policy: 2027-r1. Production: Power V4.
- Previous-season input: No previous-season data available.
- Observed completed games: 221.
- Matched forecasts: 221 / 221 (100.0%); unmatched: 0.
- Identity mismatches: 0.
- Coverage is relative to recorded results; missing results in the league source cannot be inferred.
- The V4 baseline uses neutral probabilities for unrated opponents, matching the dashboard's serving rule. The separate research V4 baseline uses zero ratings for unseen teams.
- Score promotion comparisons only use games where both teams have played. The all-game score diagnostic uses a neutral fallback for unseen teams.

**Historical replay only — never eligible for promotion.**

## Season probability metrics

| Model | Scope | Games | Accuracy | Brier ↓ | Log loss ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| power_v4 | all | 221 | 73.6% | 0.1836 | 0.5637 |
| power_v4_research | all | 221 | 74.5% | 0.1836 | 0.5637 |
| power_v5 | all | 221 | 74.5% | 0.1709 | 0.5303 |
| adaptive_v5 | all | 221 | 74.5% | 0.1704 | 0.5293 |
| faster_learning | all | 221 | 73.6% | 0.1817 | 0.5592 |

## Season score metrics (both teams observed)

| Model | Games | Goals/team MAE ↓ | Margin MAE ↓ | Total MAE ↓ | V4 agreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| current_score | 186 | 2.497 | 4.092 | 2.785 | 91.4% |
| score_challenger | 186 | 2.292 | 3.625 | 2.785 | 89.8% |

## Advisory promotion review (settled weeks only)

| Challenger | Scope | Games | Weeks | Primary error improvement | Decision |
| --- | --- | ---: | ---: | ---: | --- |
| power_v5 | all | 221 | 9 | 6.9% | historical_only |
| adaptive_v5 | all | 221 | 9 | 7.2% | historical_only |
| faster_learning | early | 131 | 8 | 1.6% | historical_only |
| weak_prior | prior_active | 0 | 0 | N/A | historical_only |
| score_challenger | both_observed | 186 | 7 | 8.2% | historical_only |

## Weekly results (week beginning Monday)

| Week | Model | Games | Brier ↓ | Goals/team MAE ↓ | Margin MAE ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| 2026-03-30 | power_v4 | 1 | 0.2500 | N/A | N/A |
| 2026-03-30 | power_v4_research | 1 | 0.2500 | N/A | N/A |
| 2026-03-30 | power_v5 | 1 | 0.2500 | N/A | N/A |
| 2026-03-30 | adaptive_v5 | 1 | 0.2500 | N/A | N/A |
| 2026-03-30 | faster_learning | 1 | 0.2500 | N/A | N/A |
| 2026-04-06 | power_v4 | 8 | 0.2188 | N/A | N/A |
| 2026-04-06 | power_v4_research | 8 | 0.2005 | N/A | N/A |
| 2026-04-06 | power_v5 | 8 | 0.1929 | N/A | N/A |
| 2026-04-06 | adaptive_v5 | 8 | 0.2092 | N/A | N/A |
| 2026-04-06 | faster_learning | 8 | 0.1919 | N/A | N/A |
| 2026-04-13 | power_v4 | 13 | 0.2253 | N/A | N/A |
| 2026-04-13 | power_v4_research | 13 | 0.2260 | N/A | N/A |
| 2026-04-13 | power_v5 | 13 | 0.2186 | N/A | N/A |
| 2026-04-13 | adaptive_v5 | 13 | 0.2156 | N/A | N/A |
| 2026-04-13 | faster_learning | 13 | 0.2210 | N/A | N/A |
| 2026-04-13 | current_score | 6 | N/A | 1.917 | 3.000 |
| 2026-04-13 | score_challenger | 6 | N/A | 2.208 | 3.265 |
| 2026-04-20 | power_v4 | 33 | 0.2236 | N/A | N/A |
| 2026-04-20 | power_v4_research | 33 | 0.2301 | N/A | N/A |
| 2026-04-20 | power_v5 | 33 | 0.2270 | N/A | N/A |
| 2026-04-20 | adaptive_v5 | 33 | 0.2192 | N/A | N/A |
| 2026-04-20 | faster_learning | 33 | 0.2277 | N/A | N/A |
| 2026-04-20 | current_score | 16 | N/A | 2.641 | 5.031 |
| 2026-04-20 | score_challenger | 16 | N/A | 2.824 | 5.340 |
| 2026-04-27 | power_v4 | 44 | 0.1857 | N/A | N/A |
| 2026-04-27 | power_v4_research | 44 | 0.1840 | N/A | N/A |
| 2026-04-27 | power_v5 | 44 | 0.1685 | N/A | N/A |
| 2026-04-27 | adaptive_v5 | 44 | 0.1699 | N/A | N/A |
| 2026-04-27 | faster_learning | 44 | 0.1810 | N/A | N/A |
| 2026-04-27 | current_score | 42 | N/A | 2.787 | 4.325 |
| 2026-04-27 | score_challenger | 42 | N/A | 2.632 | 3.807 |
| 2026-05-04 | power_v4 | 26 | 0.1915 | N/A | N/A |
| 2026-05-04 | power_v4_research | 26 | 0.1915 | N/A | N/A |
| 2026-05-04 | power_v5 | 26 | 0.1803 | N/A | N/A |
| 2026-05-04 | adaptive_v5 | 26 | 0.1803 | N/A | N/A |
| 2026-05-04 | faster_learning | 26 | 0.1890 | N/A | N/A |
| 2026-05-04 | current_score | 26 | N/A | 2.686 | 4.552 |
| 2026-05-04 | score_challenger | 26 | N/A | 2.516 | 4.414 |
| 2026-05-11 | power_v4 | 37 | 0.1432 | N/A | N/A |
| 2026-05-11 | power_v4_research | 37 | 0.1432 | N/A | N/A |
| 2026-05-11 | power_v5 | 37 | 0.1196 | N/A | N/A |
| 2026-05-11 | adaptive_v5 | 37 | 0.1196 | N/A | N/A |
| 2026-05-11 | faster_learning | 37 | 0.1430 | N/A | N/A |
| 2026-05-11 | current_score | 37 | N/A | 2.202 | 3.174 |
| 2026-05-11 | score_challenger | 37 | N/A | 2.051 | 2.856 |
| 2026-05-18 | power_v4 | 36 | 0.1735 | N/A | N/A |
| 2026-05-18 | power_v4_research | 36 | 0.1735 | N/A | N/A |
| 2026-05-18 | power_v5 | 36 | 0.1654 | N/A | N/A |
| 2026-05-18 | adaptive_v5 | 36 | 0.1654 | N/A | N/A |
| 2026-05-18 | faster_learning | 36 | 0.1735 | N/A | N/A |
| 2026-05-18 | current_score | 36 | N/A | 2.496 | 4.276 |
| 2026-05-18 | score_challenger | 36 | N/A | 2.138 | 3.329 |
| 2026-05-25 | power_v4 | 23 | 0.1551 | N/A | N/A |
| 2026-05-25 | power_v4_research | 23 | 0.1551 | N/A | N/A |
| 2026-05-25 | power_v5 | 23 | 0.1374 | N/A | N/A |
| 2026-05-25 | adaptive_v5 | 23 | 0.1374 | N/A | N/A |
| 2026-05-25 | faster_learning | 23 | 0.1551 | N/A | N/A |
| 2026-05-25 | current_score | 23 | N/A | 2.277 | 3.968 |
| 2026-05-25 | score_challenger | 23 | N/A | 1.696 | 3.005 |

## Review rules

- Only the frozen policy's prospective snapshots qualify. Current, unfinished week is excluded from review.
- Unresolved forecast/result identity mismatches block review, even when coverage is otherwise sufficient.
- At least 80% forecast coverage, 100 matching games over four settled game weeks (50 over three weeks for early-game faster-learning and active-prior challengers).
- At least 3% lower primary error (Brier or per-team goal MAE), improvement in at least two of the last three settled game weeks.
- Probability guardrails: no worse log loss and winner accuracy no more than one percentage point lower.
- Score guardrails: no worse margin or total MAE and V4 favorite agreement no more than two points lower.
- These are conservative operational review thresholds, not a statistical significance claim. No automatic promotion or changes to production/Streamlit.
