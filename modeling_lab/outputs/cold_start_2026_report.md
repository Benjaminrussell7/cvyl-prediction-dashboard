# 2026 early-season cold-start experiment

- Completed games: 156; date range: 2026-04-04 through 2026-05-17.
- First five games for either team: 129 matchups.
- At least one unseen team: 39; both unseen: 13.
- Previous-season source: No previous-season data available.
- Matchups with at least one qualifying previous-season rating: 0.
- Whole-date replay: no target-day or later result enters current ratings.
- Neutral probabilities receive half credit for expected winner accuracy; actual ties are excluded from accuracy and scored as half-results for Brier/log loss.

| Bucket | Model | Games | Accuracy | Pick coverage | Brier | Log loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| all games | neutral | 156 | 50.0% | 0.0% | 0.2436 | 0.6931 |
| all games | power_v4 | 156 | 70.1% | 91.4% | 0.1959 | 0.5926 |
| all games | power_v5_shadow | 156 | 70.1% | 91.4% | 0.1853 | 0.5655 |
| all games | cautious_start | 156 | 70.1% | 91.4% | 0.2028 | 0.6080 |
| all games | faster_learning | 156 | 71.4% | 91.4% | 0.1930 | 0.5857 |
| all games | adaptive_v5 | 156 | 70.1% | 91.4% | 0.1846 | 0.5643 |
| first 5 games (either team) | neutral | 129 | 50.0% | 0.0% | 0.2461 | 0.6931 |
| first 5 games (either team) | power_v4 | 129 | 68.1% | 89.8% | 0.2030 | 0.6030 |
| first 5 games (either team) | power_v5_shadow | 129 | 68.1% | 89.8% | 0.1923 | 0.5764 |
| first 5 games (either team) | cautious_start | 129 | 68.1% | 89.8% | 0.2114 | 0.6217 |
| first 5 games (either team) | faster_learning | 129 | 69.7% | 89.8% | 0.1995 | 0.5947 |
| first 5 games (either team) | adaptive_v5 | 129 | 68.1% | 89.8% | 0.1915 | 0.5748 |
| both teams unseen | neutral | 13 | 50.0% | 0.0% | 0.2500 | 0.6931 |
| both teams unseen | power_v4 | 13 | 50.0% | 0.0% | 0.2500 | 0.6931 |
| both teams unseen | power_v5_shadow | 13 | 50.0% | 0.0% | 0.2500 | 0.6931 |
| both teams unseen | cautious_start | 13 | 50.0% | 0.0% | 0.2500 | 0.6931 |
| both teams unseen | faster_learning | 13 | 50.0% | 0.0% | 0.2500 | 0.6931 |
| both teams unseen | adaptive_v5 | 13 | 50.0% | 0.0% | 0.2500 | 0.6931 |
| one team unseen | neutral | 26 | 50.0% | 0.0% | 0.2404 | 0.6931 |
| one team unseen | power_v4 | 26 | 48.0% | 100.0% | 0.2398 | 0.6921 |
| one team unseen | power_v5_shadow | 26 | 48.0% | 100.0% | 0.2427 | 0.6981 |
| one team unseen | cautious_start | 26 | 48.0% | 100.0% | 0.2390 | 0.6904 |
| one team unseen | faster_learning | 26 | 48.0% | 100.0% | 0.2427 | 0.6982 |
| one team unseen | adaptive_v5 | 26 | 48.0% | 100.0% | 0.2390 | 0.6904 |
| 1-2 prior games | neutral | 47 | 50.0% | 0.0% | 0.2447 | 0.6931 |
| 1-2 prior games | power_v4 | 47 | 71.7% | 100.0% | 0.1949 | 0.5896 |
| 1-2 prior games | power_v5_shadow | 47 | 71.7% | 100.0% | 0.1809 | 0.5561 |
| 1-2 prior games | cautious_start | 47 | 71.7% | 100.0% | 0.2095 | 0.6215 |
| 1-2 prior games | faster_learning | 47 | 76.1% | 100.0% | 0.1867 | 0.5710 |
| 1-2 prior games | adaptive_v5 | 47 | 71.7% | 100.0% | 0.1809 | 0.5561 |
| 3-4 prior games | neutral | 43 | 50.0% | 0.0% | 0.2500 | 0.6931 |
| 3-4 prior games | power_v4 | 43 | 81.4% | 100.0% | 0.1755 | 0.5366 |
| 3-4 prior games | power_v5_shadow | 43 | 81.4% | 100.0% | 0.1568 | 0.4897 |
| 3-4 prior games | cautious_start | 43 | 81.4% | 100.0% | 0.1850 | 0.5587 |
| 3-4 prior games | faster_learning | 43 | 81.4% | 100.0% | 0.1720 | 0.5283 |
| 3-4 prior games | adaptive_v5 | 43 | 81.4% | 100.0% | 0.1568 | 0.4897 |
| 5+ prior games | neutral | 27 | 50.0% | 0.0% | 0.2315 | 0.6931 |
| 5+ prior games | power_v4 | 27 | 80.0% | 100.0% | 0.1620 | 0.5426 |
| 5+ prior games | power_v5_shadow | 27 | 80.0% | 100.0% | 0.1517 | 0.5137 |
| 5+ prior games | cautious_start | 27 | 80.0% | 100.0% | 0.1620 | 0.5426 |
| 5+ prior games | faster_learning | 27 | 80.0% | 100.0% | 0.1620 | 0.5426 |
| 5+ prior games | adaptive_v5 | 27 | 80.0% | 100.0% | 0.1517 | 0.5137 |

## Fixed research rules

- Cautious start: reduce confidence toward 50% by up to half, fading after five games.
- Faster learning: temporarily reduce the final v4 shrinkage on observed team ratings, fading after five games.
- Weak prior: for a matching team in the same division from the immediately previous season with at least three games, retain 20% of its v4 rating, capped at ±1 rating unit; fade the contribution to zero by five games.
- Power v5 uses the already-frozen shadow calibration; it is not re-fit here.
- Adaptive v5: use cautious v4 probabilities when either team is unseen, and frozen v5 once both have played. Proposed after viewing the 2026 buckets; its 2026 results are post-hoc.

## Interpretation

The variants are research-only and do not modify production ratings or Streamlit. The 2026 analysis is retrospective, not independent validation of a newly selected variant. Same-name teams can have entirely different youth rosters. A prior-season snapshot may also be incomplete.
Cross-season carryover is not evaluated because no qualifying previous-season team data exists.
Keep the alternatives frozen and compare them prospectively on new-season results before considering a promotion.
