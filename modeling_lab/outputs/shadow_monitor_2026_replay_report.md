# 2026 model monitor — retrospective

- Review cutoff: 2026-05-18 (completed dates strictly before this date).
- Frozen policy: 2027-r1. Production: Power V4.
- Previous-season input: No previous-season data available.
- Observed completed games: 156.
- Matched forecasts: 156 / 156 (100.0%); unmatched: 0.
- Identity mismatches: 0.
- Coverage is relative to recorded results; missing results in the league source cannot be inferred.
- The V4 baseline uses neutral probabilities for unrated opponents, matching the dashboard's serving rule. The separate research V4 baseline uses zero ratings for unseen teams.
- Score promotion comparisons only use games where both teams have played. The all-game score diagnostic uses a neutral fallback for unseen teams.

**Historical replay only — never eligible for promotion.**

## Season probability metrics

| Model | Scope | Games | Accuracy | Brier ↓ | Log loss ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| power_v4 | all | 156 | 70.4% | 0.1960 | 0.5928 |
| power_v4_research | all | 156 | 70.1% | 0.1959 | 0.5926 |
| power_v5 | all | 156 | 70.1% | 0.1853 | 0.5655 |
| adaptive_v5 | all | 156 | 70.1% | 0.1846 | 0.5643 |
| faster_learning | all | 156 | 71.4% | 0.1930 | 0.5857 |

## Season score metrics (both teams observed)

| Model | Games | Goals/team MAE ↓ | Margin MAE ↓ | Total MAE ↓ | V4 agreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| current_score | 117 | 2.562 | 4.162 | 3.081 | 90.6% |
| score_challenger | 117 | 2.470 | 3.961 | 3.081 | 88.9% |

## Advisory promotion review (settled weeks only)

| Challenger | Scope | Games | Weeks | Primary error improvement | Decision |
| --- | --- | ---: | ---: | ---: | --- |
| power_v5 | all | 156 | 7 | 5.5% | historical_only |
| adaptive_v5 | all | 156 | 7 | 5.8% | historical_only |
| faster_learning | early | 129 | 7 | 1.8% | historical_only |
| weak_prior | prior_active | 0 | 0 | N/A | historical_only |
| score_challenger | both_observed | 117 | 5 | 3.6% | historical_only |

## Weekly results (week beginning Monday)

| Week | Model | Games | Brier ↓ | Goals/team MAE ↓ | Margin MAE ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| 2026-03-30 | power_v4 | 1 | 0.2500 | N/A | N/A |
| 2026-03-30 | power_v4_research | 1 | 0.2500 | N/A | N/A |
| 2026-03-30 | power_v5 | 1 | 0.2500 | N/A | N/A |
| 2026-03-30 | adaptive_v5 | 1 | 0.2500 | N/A | N/A |
| 2026-03-30 | faster_learning | 1 | 0.2500 | N/A | N/A |
| 2026-04-06 | power_v4 | 7 | 0.2143 | N/A | N/A |
| 2026-04-06 | power_v4_research | 7 | 0.2033 | N/A | N/A |
| 2026-04-06 | power_v5 | 7 | 0.1989 | N/A | N/A |
| 2026-04-06 | adaptive_v5 | 7 | 0.2085 | N/A | N/A |
| 2026-04-06 | faster_learning | 7 | 0.1983 | N/A | N/A |
| 2026-04-13 | power_v4 | 14 | 0.2305 | N/A | N/A |
| 2026-04-13 | power_v4_research | 14 | 0.2335 | N/A | N/A |
| 2026-04-13 | power_v5 | 14 | 0.2295 | N/A | N/A |
| 2026-04-13 | adaptive_v5 | 14 | 0.2243 | N/A | N/A |
| 2026-04-13 | faster_learning | 14 | 0.2309 | N/A | N/A |
| 2026-04-13 | current_score | 5 | N/A | 2.125 | 3.250 |
| 2026-04-13 | score_challenger | 5 | N/A | 2.478 | 3.660 |
| 2026-04-20 | power_v4 | 33 | 0.2284 | N/A | N/A |
| 2026-04-20 | power_v4_research | 33 | 0.2325 | N/A | N/A |
| 2026-04-20 | power_v5 | 33 | 0.2304 | N/A | N/A |
| 2026-04-20 | adaptive_v5 | 33 | 0.2247 | N/A | N/A |
| 2026-04-20 | faster_learning | 33 | 0.2309 | N/A | N/A |
| 2026-04-20 | current_score | 15 | N/A | 2.656 | 5.044 |
| 2026-04-20 | score_challenger | 15 | N/A | 2.677 | 5.008 |
| 2026-04-27 | power_v4 | 44 | 0.1812 | N/A | N/A |
| 2026-04-27 | power_v4_research | 44 | 0.1795 | N/A | N/A |
| 2026-04-27 | power_v5 | 44 | 0.1615 | N/A | N/A |
| 2026-04-27 | adaptive_v5 | 44 | 0.1629 | N/A | N/A |
| 2026-04-27 | faster_learning | 44 | 0.1738 | N/A | N/A |
| 2026-04-27 | current_score | 42 | N/A | 2.714 | 4.145 |
| 2026-04-27 | score_challenger | 42 | N/A | 2.582 | 3.738 |
| 2026-05-04 | power_v4 | 28 | 0.2064 | N/A | N/A |
| 2026-05-04 | power_v4_research | 28 | 0.2049 | N/A | N/A |
| 2026-05-04 | power_v5 | 28 | 0.1988 | N/A | N/A |
| 2026-05-04 | adaptive_v5 | 28 | 0.2001 | N/A | N/A |
| 2026-05-04 | faster_learning | 28 | 0.2022 | N/A | N/A |
| 2026-05-04 | current_score | 26 | N/A | 2.789 | 4.755 |
| 2026-05-04 | score_challenger | 26 | N/A | 2.658 | 4.717 |
| 2026-05-11 | power_v4 | 29 | 0.1488 | N/A | N/A |
| 2026-05-11 | power_v4_research | 29 | 0.1488 | N/A | N/A |
| 2026-05-11 | power_v5 | 29 | 0.1299 | N/A | N/A |
| 2026-05-11 | adaptive_v5 | 29 | 0.1299 | N/A | N/A |
| 2026-05-11 | faster_learning | 29 | 0.1486 | N/A | N/A |
| 2026-05-11 | current_score | 29 | N/A | 2.167 | 3.356 |
| 2026-05-11 | score_challenger | 29 | N/A | 2.031 | 3.114 |

## Review rules

- Only the frozen policy's prospective snapshots qualify. Current, unfinished week is excluded from review.
- Unresolved forecast/result identity mismatches block review, even when coverage is otherwise sufficient.
- At least 80% forecast coverage, 100 matching games over four settled game weeks (50 over three weeks for early-game faster-learning and active-prior challengers).
- At least 3% lower primary error (Brier or per-team goal MAE), improvement in at least two of the last three settled game weeks.
- Probability guardrails: no worse log loss and winner accuracy no more than one percentage point lower.
- Score guardrails: no worse margin or total MAE and V4 favorite agreement no more than two points lower.
- These are conservative operational review thresholds, not a statistical significance claim. No automatic promotion or changes to production/Streamlit.
