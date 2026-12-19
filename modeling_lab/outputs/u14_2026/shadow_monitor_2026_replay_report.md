# 2026 model monitor — retrospective

- Review cutoff: 2026-06-01 (completed dates strictly before this date).
- Frozen forecast policy: 2027-r1. Review policy: 2027-review-r2.
- Configured serving models: Power V4 / current_formula. Comparison baseline: Power V4 / current score formula.
- Previous-season input: No previous-season data available.
- Observed completed games: 207.
- Matched forecasts: 207 / 207 (100.0%); unmatched: 0.
- Identity mismatches: 0.
- Coverage is relative to recorded results; missing results in the league source cannot be inferred.
- The V4 baseline uses neutral probabilities for unrated opponents, matching the dashboard's serving rule. The separate research V4 baseline uses zero ratings for unseen teams.
- Score promotion comparisons only use games where both teams have played. The all-game score diagnostic uses a neutral fallback for unseen teams.

**Historical replay only — never eligible for promotion.**

## Season probability metrics

| Model | Scope | Games | Accuracy | Brier ↓ | Log loss ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| power_v4 | all | 207 | 69.9% | 0.1877 | 0.5819 |
| power_v4_research | all | 207 | 74.0% | 0.1804 | 0.5668 |
| power_v5 | all | 207 | 74.0% | 0.1710 | 0.5401 |
| adaptive_v5 | all | 207 | 74.0% | 0.1766 | 0.5526 |
| faster_learning | all | 207 | 73.5% | 0.1779 | 0.5610 |

## Season score metrics (both teams observed)

| Model | Games | Goals/team MAE ↓ | Margin MAE ↓ | Total MAE ↓ | V4 agreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| current_score | 174 | 2.871 | 4.876 | 3.137 | 87.9% |
| score_challenger | 174 | 2.492 | 4.090 | 3.137 | 92.0% |

## Advisory checkpoints (promotion uses settled weeks only)

| Challenger | Scope | Matched to date | Settled games | Settled weeks | Primary error improvement (settled) | Decision |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| power_v5 | all | 207 | 207 | 9 | 8.9% | historical_only |
| adaptive_v5 | all | 207 | 207 | 9 | 5.9% | historical_only |
| faster_learning | early | 136 | 136 | 9 | 7.2% | historical_only |
| weak_prior | prior_active | 0 | 0 | 0 | N/A | historical_only |
| score_challenger | both_observed | 174 | 174 | 8 | 13.2% | historical_only |

## Weekly results (week beginning Monday)

| Week | Model | Games | Brier ↓ | Goals/team MAE ↓ | Margin MAE ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| 2026-03-30 | power_v4 | 1 | 0.2500 | N/A | N/A |
| 2026-03-30 | power_v4_research | 1 | 0.2500 | N/A | N/A |
| 2026-03-30 | power_v5 | 1 | 0.2500 | N/A | N/A |
| 2026-03-30 | adaptive_v5 | 1 | 0.2500 | N/A | N/A |
| 2026-03-30 | faster_learning | 1 | 0.2500 | N/A | N/A |
| 2026-04-06 | power_v4 | 12 | 0.2443 | N/A | N/A |
| 2026-04-06 | power_v4_research | 12 | 0.2201 | N/A | N/A |
| 2026-04-06 | power_v5 | 12 | 0.2075 | N/A | N/A |
| 2026-04-06 | adaptive_v5 | 12 | 0.2292 | N/A | N/A |
| 2026-04-06 | faster_learning | 12 | 0.2058 | N/A | N/A |
| 2026-04-06 | current_score | 1 | N/A | 2.500 | 5.000 |
| 2026-04-06 | score_challenger | 1 | N/A | 3.111 | 6.222 |
| 2026-04-13 | power_v4 | 8 | 0.2163 | N/A | N/A |
| 2026-04-13 | power_v4_research | 8 | 0.1945 | N/A | N/A |
| 2026-04-13 | power_v5 | 8 | 0.1754 | N/A | N/A |
| 2026-04-13 | adaptive_v5 | 8 | 0.1944 | N/A | N/A |
| 2026-04-13 | faster_learning | 8 | 0.1834 | N/A | N/A |
| 2026-04-13 | current_score | 3 | N/A | 4.208 | 7.972 |
| 2026-04-13 | score_challenger | 3 | N/A | 4.066 | 7.096 |
| 2026-04-20 | power_v4 | 27 | 0.2514 | N/A | N/A |
| 2026-04-20 | power_v4_research | 27 | 0.2164 | N/A | N/A |
| 2026-04-20 | power_v5 | 27 | 0.2164 | N/A | N/A |
| 2026-04-20 | adaptive_v5 | 27 | 0.2408 | N/A | N/A |
| 2026-04-20 | faster_learning | 27 | 0.2184 | N/A | N/A |
| 2026-04-20 | current_score | 15 | N/A | 4.022 | 6.528 |
| 2026-04-20 | score_challenger | 15 | N/A | 3.436 | 5.399 |
| 2026-04-27 | power_v4 | 39 | 0.2108 | N/A | N/A |
| 2026-04-27 | power_v4_research | 39 | 0.2082 | N/A | N/A |
| 2026-04-27 | power_v5 | 39 | 0.2034 | N/A | N/A |
| 2026-04-27 | adaptive_v5 | 39 | 0.2057 | N/A | N/A |
| 2026-04-27 | faster_learning | 39 | 0.2046 | N/A | N/A |
| 2026-04-27 | current_score | 35 | N/A | 2.945 | 5.113 |
| 2026-04-27 | score_challenger | 35 | N/A | 2.507 | 4.171 |
| 2026-05-04 | power_v4 | 32 | 0.1633 | N/A | N/A |
| 2026-05-04 | power_v4_research | 32 | 0.1633 | N/A | N/A |
| 2026-05-04 | power_v5 | 32 | 0.1542 | N/A | N/A |
| 2026-05-04 | adaptive_v5 | 32 | 0.1542 | N/A | N/A |
| 2026-05-04 | faster_learning | 32 | 0.1605 | N/A | N/A |
| 2026-05-04 | current_score | 32 | N/A | 2.562 | 4.288 |
| 2026-05-04 | score_challenger | 32 | N/A | 2.285 | 3.694 |
| 2026-05-11 | power_v4 | 34 | 0.1673 | N/A | N/A |
| 2026-05-11 | power_v4_research | 34 | 0.1673 | N/A | N/A |
| 2026-05-11 | power_v5 | 34 | 0.1578 | N/A | N/A |
| 2026-05-11 | adaptive_v5 | 34 | 0.1578 | N/A | N/A |
| 2026-05-11 | faster_learning | 34 | 0.1644 | N/A | N/A |
| 2026-05-11 | current_score | 34 | N/A | 2.427 | 4.080 |
| 2026-05-11 | score_challenger | 34 | N/A | 2.225 | 3.829 |
| 2026-05-18 | power_v4 | 31 | 0.1498 | N/A | N/A |
| 2026-05-18 | power_v4_research | 31 | 0.1498 | N/A | N/A |
| 2026-05-18 | power_v5 | 31 | 0.1313 | N/A | N/A |
| 2026-05-18 | adaptive_v5 | 31 | 0.1313 | N/A | N/A |
| 2026-05-18 | faster_learning | 31 | 0.1499 | N/A | N/A |
| 2026-05-18 | current_score | 31 | N/A | 3.164 | 5.849 |
| 2026-05-18 | score_challenger | 31 | N/A | 2.602 | 4.589 |
| 2026-05-25 | power_v4 | 23 | 0.1469 | N/A | N/A |
| 2026-05-25 | power_v4_research | 23 | 0.1469 | N/A | N/A |
| 2026-05-25 | power_v5 | 23 | 0.1349 | N/A | N/A |
| 2026-05-25 | adaptive_v5 | 23 | 0.1349 | N/A | N/A |
| 2026-05-25 | faster_learning | 23 | 0.1471 | N/A | N/A |
| 2026-05-25 | current_score | 23 | N/A | 2.545 | 3.712 |
| 2026-05-25 | score_challenger | 23 | N/A | 2.157 | 2.895 |

## Review rules

- Only the frozen policy's prospective snapshots qualify. Current, unfinished week counts for the initial checkpoint but not for promotion.
- Unresolved forecast/result identity mismatches block review, even when coverage is otherwise sufficient.
- Initial review at 20 matched games for V5, Adaptive V5 and the score challenger (scope-specific).
- Manual promotion review: at least 80% forecast coverage, 40 matched games over two settled game weeks (50 over three weeks for early-game faster-learning and active-prior challengers).
- At least 3% lower primary error (Brier or per-team goal MAE), improvement in at least two of the last three settled game weeks.
- Probability guardrails: no worse log loss and winner accuracy no more than one percentage point lower.
- Score guardrails: no worse margin or total MAE and V4 favorite agreement no more than two points lower.
- These are conservative operational review thresholds, not a statistical significance claim. No automatic promotion: serving changes require explicit edits to config/model_policy.yml. A retain_v4 decision after promotion is a signal to review rollback.
