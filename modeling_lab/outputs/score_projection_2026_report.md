# 2026 score projection experiment

- Completed games: 156; both teams previously observed: 117.
- Development-selected candidate: `ridge_light_margin_current_total`.
- Ratings and scoring profiles are frozen before each whole game date.
- The current-formula benchmark exactly matches production scoring for observed teams. For unobserved teams, this lab uses the prior league mean (six goals per team before any completed games), rather than excluding matchups where production cannot return scores.
- All projections are nonnegative, and projected margin and total are derived from the same pair of scores.
- Development: 102 games, 2026-04-04 through 2026-05-04.
- Holdout: 54 games, 2026-05-05 through 2026-05-17.

| Window | Model | Scope | Games | Team goals MAE | Margin MAE | Total MAE | Total bias | V4 favorite agreement |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| development | current_formula | all | 102 | 2.898 | 4.868 | 3.285 | -0.037 | 89.9% |
| development | current_formula | both_observed | 65 | 2.632 | 4.281 | 3.337 | -0.296 | 90.8% |
| development | league_average | all | 102 | 3.377 | 5.618 | 3.721 | -0.049 | 0.0% |
| development | league_average | both_observed | 65 | 3.230 | 5.523 | 3.693 | -0.580 | 0.0% |
| development | shrunken_average | all | 102 | 3.081 | 5.142 | 3.406 | -0.035 | 91.0% |
| development | shrunken_average | both_observed | 65 | 2.833 | 4.777 | 3.309 | -0.472 | 92.3% |
| development | ridge_offense_defense | all | 102 | 2.918 | 4.793 | 3.348 | +0.018 | 92.1% |
| development | ridge_offense_defense | both_observed | 65 | 2.625 | 4.257 | 3.262 | -0.356 | 90.8% |
| development | ridge_light | all | 102 | 2.847 | 4.632 | 3.350 | +0.054 | 88.8% |
| development | ridge_light | both_observed | 65 | 2.546 | 4.020 | 3.303 | -0.261 | 86.2% |
| development | power_margin_shrunken_total | all | 102 | 2.999 | 4.927 | 3.406 | -0.035 | 100.0% |
| development | power_margin_shrunken_total | both_observed | 65 | 2.713 | 4.457 | 3.309 | -0.472 | 100.0% |
| development | power_margin_ridge_total | all | 102 | 2.970 | 4.927 | 3.348 | +0.018 | 100.0% |
| development | power_margin_ridge_total | both_observed | 65 | 2.692 | 4.457 | 3.262 | -0.356 | 100.0% |
| development | blended_margin_ridge_total | all | 102 | 2.940 | 4.851 | 3.348 | +0.018 | 96.6% |
| development | blended_margin_ridge_total | both_observed | 65 | 2.653 | 4.342 | 3.262 | -0.356 | 96.9% |
| development | ridge_margin_current_total | all | 102 | 2.905 | 4.793 | 3.285 | -0.037 | 92.1% |
| development | ridge_margin_current_total | both_observed | 65 | 2.654 | 4.257 | 3.337 | -0.296 | 90.8% |
| development | ridge_light_margin_current_total | all | 102 | 2.836 | 4.632 | 3.285 | -0.037 | 88.8% |
| development | ridge_light_margin_current_total | both_observed | 65 | 2.560 | 4.020 | 3.337 | -0.296 | 86.2% |
| development | power_margin_current_total | all | 102 | 2.949 | 4.927 | 3.285 | -0.037 | 100.0% |
| development | power_margin_current_total | both_observed | 65 | 2.710 | 4.457 | 3.337 | -0.296 | 100.0% |
| holdout | current_formula | all | 54 | 2.427 | 3.951 | 2.723 | -0.585 | 90.7% |
| holdout | current_formula | both_observed | 52 | 2.476 | 4.014 | 2.760 | -0.540 | 90.4% |
| holdout | ridge_light_margin_current_total | all | 54 | 2.302 | 3.796 | 2.723 | -0.585 | 90.7% |
| holdout | ridge_light_margin_current_total | both_observed | 52 | 2.357 | 3.887 | 2.760 | -0.540 | 92.3% |

## Decision

- team_goals_mae: 2.427 → 2.302 (-0.125 goals).
- margin_mae: 3.951 → 3.796 (-0.154 goals).
- total_goals_mae: 2.723 → 2.723 (+0.000 goals).
- Passes retrospective error gate; continue research in shadow; no production promotion.

## Method and limitations

- Opponent-adjusted scoring fits regularized attack and concession coefficients from completed earlier results.
- The lighter ridge model uses penalty 1.5; the standard candidate uses 3.0. A separate power-margin score rule uses the previously frozen 1.5× V4 margin scale.
- After inspecting the initial development errors, three additional candidates retained the current total-goals formula while replacing the projected margin. The baseline's holdout metrics were already visible, but no alternative holdout results were examined before this follow-up selection.
- Selection minimizes development per-team goals MAE, with no regression in margin or total MAE.
- A score model can disagree with Power V4's favorite. The agreement column reports this separately; the research score model never replaces calibrated win probabilities.
- This dataset is a partial single season, not independent prospective validation. The 2027 shadow comparison freezes the selected candidate and never fits new selection rules to 2027 outcomes.
- No production model, data pipeline, or Streamlit page is modified by this experiment.
