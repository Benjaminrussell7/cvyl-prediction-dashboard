# Recovered 2026 late-season validation

Historical replay of the **unchanged frozen** 2027-r1 shadow policy on the
reconciled regular-season archive. Each forecast uses only games with dates
strictly earlier than the target date; no June games or outcomes are included.
The recovered dataset contains 221 regular-season games, 151 matching
historical game IDs and 70 newly verified games. The separate 59-game window
from May 18 to May 31 comes entirely after the original snapshot's last date.
This is a stronger out-of-original-window check, not a prospective trial.

| Metric | Production V4 | Frozen V5 | Adaptive V5 |
| --- | ---: | ---: | ---: |
| All 221: winner accuracy | 73.6% | 74.5% | 74.5% |
| All 221: Brier score | 0.1836 | 0.1709 | 0.1704 |
| All 221: log loss | 0.5637 | 0.5303 | 0.5293 |
| May 18–31: winner accuracy | 75.9% | 75.9% | 75.9% |
| May 18–31: Brier score | 0.1663 | 0.1545 | 0.1545 |
| May 18–31: log loss | 0.5199 | 0.4838 | 0.4838 |

Winner accuracy excludes ties and gives neutral predictions half credit.
Frozen V5 improved late-window Brier by approximately 7.1%, with identical
winner accuracy. This is better probability calibration, not additional
winning picks. All 59 late games had previously observed teams.

| Score projection metric, May 18–31 | Current formula | Frozen challenger |
| --- | ---: | ---: |
| Goals per team MAE | 2.411 | 1.966 |
| Margin MAE | 4.156 | 3.202 |
| Total goals MAE | 2.345 | 2.345 |

Goal error improved by approximately 18.5% and margin error by 22.9%;
total-goals error stayed unchanged by design. The frozen candidates
were not retuned; these results are retrospective and depend on the
best-available archive. Missing/unreported games may bias the estimates.
No model promotion or dashboard refresh was performed.
