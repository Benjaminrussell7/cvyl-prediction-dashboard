# Power v5 challenger: chronological validation

- Development: 102 games through 2026-05-04.
- Holdout: 54 games from 2026-05-05 through 2026-05-17.
- Each day's ratings use only earlier dates. The calibration candidate is frozen before the holdout.
- Selected using development only: `static_scale_2_0_cap_90`; logistic scale 2, maximum probability 90%, minimum prior games 0.
- Winner accuracy excludes ties; Brier and log loss treat ties as a half-result.

| Window | Model | Accuracy | Brier | Log loss | Avg. favorite probability |
| --- | --- | ---: | ---: | ---: | ---: |
| development | power_v4 | 69.0% | 0.2067 | 0.6128 | 57.4% |
| development | static_scale_2_5 | 69.0% | 0.2022 | 0.6020 | 58.7% |
| development | static_scale_2_0 | 69.0% | 0.1971 | 0.5890 | 60.6% |
| development | static_scale_2_0_cap_90 | 69.0% | 0.1970 | 0.5885 | 60.6% |
| development | age_aware_scale_2_5 | 69.0% | 0.2047 | 0.6078 | 57.9% |
| development | age_aware_scale_2_0 | 69.0% | 0.2025 | 0.6019 | 58.5% |
| holdout | power_v4 | 76.9% | 0.1755 | 0.5543 | 62.8% |
| holdout | static_scale_2_0_cap_90 | 76.9% | 0.1630 | 0.5221 | 67.8% |

- Holdout Brier change: -0.0125.
- Holdout log-loss change: -0.0322.
- Margin multiplier selected on development: 1.50x; holdout MAE 4.012 vs 4.091 goals for Power v4.
- Decision: passes the retrospective holdout gate; run in shadow next season.

This is a retrospective test on one small season. Earlier analysis of that season informed the candidate hypotheses, so the holdout is not an independent season. Do not promote based on this result alone.
