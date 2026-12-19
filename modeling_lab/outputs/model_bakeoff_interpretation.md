# Model Bakeoff Interpretation

Dataset: refreshed local production data with 156 completed games.

## Summary

| variant_label | winner_accuracy | brier_score | log_loss | margin_mae | calibration_gap | deeper_work_candidate |
| --- | --- | --- | --- | --- | --- | --- |
| Colley-style win/loss rating | 0.6987 | 0.1940 | 0.5826 | 4.8151 | -0.0157 | False |
| Power v4 opponent-adjusted | 0.7051 | 0.1954 | 0.5915 | 4.7489 | 0.1120 | False |
| Simple ensemble: Power v4 + Massey + Bradley-Terry | 0.7051 | 0.1964 | 0.6677 | 4.5077 | -0.1140 | False |
| Bradley-Terry style win probability | 0.6731 | 0.2171 | 0.6642 | 4.9373 | -0.1072 | False |
| Massey-style margin rating | 0.7179 | 0.2190 | 1.4904 | 4.5603 | -0.1752 | False |
| PageRank/network strength rating | 0.6603 | 0.2323 | 0.9209 | 5.0593 | -0.0685 | False |

## Strongest Overall Model

Best by Brier/log-loss ordering: Colley-style win/loss rating (Brier 0.1940, log loss 0.5826, winner accuracy 0.699).
Power v4 benchmark: Brier 0.1954, log loss 0.5915, margin MAE 4.749.

## Ranking Comparison

- Massey-style margin rating top five: Suffield 12U, Westfield 12U Red, Minnechaug 12U, Suffield Juniors 1 Blue, West Hartford 12U Gold. Mean absolute top-20 rank delta vs Power v4: 7.4.
- Colley-style win/loss rating top five: Westfield 12U Red, West Hartford 12U Gold, RHAM 12U, Suffield 12U, Somers 12U White. Mean absolute top-20 rank delta vs Power v4: 3.6.
- Bradley-Terry style win probability top five: RHAM 12U, West Hartford 12U Gold, Westfield 12U Red, West Hartford 12U Green, Somers 12U White. Mean absolute top-20 rank delta vs Power v4: 4.2.
- PageRank/network strength rating top five: Westfield 12U Red, Minnechaug 12U, Suffield 12U, RHAM 12U, West Hartford 12U Gold. Mean absolute top-20 rank delta vs Power v4: 4.0.
- Simple ensemble: Power v4 + Massey + Bradley-Terry top five: West Hartford 12U Gold, Westfield 12U Red, Suffield 12U, RHAM 12U, Minnechaug 12U. Mean absolute top-20 rank delta vs Power v4: 1.2.

## Recommendation

No challenger satisfies the acceptance rule. Power v4 remains the recommended production model.

This was a lab-only research bakeoff. No production code or UI was changed.