from __future__ import annotations

import pandas as pd
import pytest

from cvyl_scraper.model_reliability import build_power_v4_reliability_summary


def test_power_v4_reliability_summary_reports_fixed_sample_buckets() -> None:
    comparison = pd.DataFrame(
        [
            _comparison_row(0, 0.55, True),
            _comparison_row(1, 0.60, False),
            _comparison_row(2, 0.65, True, actual_winner="Tie"),
            _comparison_row(3, 0.70, True),
            _comparison_row(5, 0.75, True),
        ]
    )

    summary = build_power_v4_reliability_summary(comparison)

    assert summary["prior_games_bucket"].tolist() == [
        "0 prior games",
        "1-2 prior games",
        "3-4 prior games",
        "5+ prior games",
    ]
    assert summary["games"].tolist() == [1, 2, 1, 1]
    assert summary["ties"].tolist() == [0, 1, 0, 0]
    assert summary["brier_score"].between(0, 1).all()
    assert summary["log_loss"].ge(0).all()


def test_power_v4_reliability_summary_excludes_ties_from_winner_accuracy() -> None:
    comparison = pd.DataFrame(
        [
            _comparison_row(1, 0.60, False),
            _comparison_row(2, 0.65, False, actual_winner="Tie"),
        ]
    )

    summary = build_power_v4_reliability_summary(comparison)
    early = summary[summary["prior_games_bucket"] == "1-2 prior games"].iloc[0]

    assert early["winner_accuracy"] == 0.0
    assert early["actual_favorite_result_rate"] == 0.25


def test_power_v4_reliability_summary_requires_rolling_sample_columns() -> None:
    with pytest.raises(ValueError, match="power_v4_min_prior_games"):
        build_power_v4_reliability_summary(pd.DataFrame({"actual_winner": ["Avon"]}))


def _comparison_row(
    prior_games: int,
    probability: float,
    correct: bool,
    *,
    actual_winner: str = "Avon",
) -> dict[str, object]:
    return {
        "actual_winner": actual_winner,
        "power_v4_correct": correct,
        "power_v4_win_probability": probability,
        "power_v4_min_prior_games": prior_games,
    }
