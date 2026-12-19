# Adaptive V5 — 2027 opening-day champion decision

**Decision date:** December 19, 2026. Owner explicitly approved promotion.
**Scope:** Local release configuration; no production deployment.
**Probability champion:** Adaptive V5. **Rollback model:** Power V4.
**Score model:** Current formula, unchanged.

## Evidence

The frozen U12-selected Adaptive V5 was replayed using only results before
each evaluated game date. No U14 outcome was used to retune its parameters.

| Age group | Games | V4 Brier | Adaptive V5 Brier | Relative reduction | Winner accuracy V4 → V5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| U12 | 221 | 0.1836 | 0.1704 | 7.2% | 73.6% → 74.5% |
| U14 | 207 | 0.1877 | 0.1766 | 5.9% | 69.9% → 74.0% |

Across 428 recovered regular-season games, pooled Brier error fell about
6.6%. In each age group, eight weeks improved and one tied V4; no evaluated
week had worse Brier. Log loss also improved in both. Sources: the separate
2026 replay reports under `recovered_2026/` and `u14_2026/`.

This is retrospective cross-age-group evidence, not independent prospective
2027 validation. Some league results were not recorded or were quarantined.
V5 was developed using U12 history. Adaptive V5 was favored for its frozen
cautious behavior with unrated teams rather than retuning to the U14 outcome.

## Operational safeguards

- Set `probability_model: adaptive_v5` in `config/model_policy.yml`.
  Roll back with `probability_model: power_v4` after explicit review.
- Prediction and tournament simulation use the same serving policy.
- V4 team ratings/rank order and the existing score formula do not change.
- Both frozen probability forecasts continue to be locked independently
  under unchanged forecast policy 2027-r1.
- Review policy 2027-review-r3 uses the 20 matched-game diagnostic checkpoint
  and 40 matched games across two settled active weeks for a retention or
  rollback review. Existing coverage, identity, Brier, accuracy, log-loss
  and consistency gates remain in force, separately by age group.
- Decisions are advisory. No automatic deployment, promotion or rollback.
- Keep the Streamlit design intact; historical V4 dashboard metrics remain
  labeled V4. No model parameter refitting.
