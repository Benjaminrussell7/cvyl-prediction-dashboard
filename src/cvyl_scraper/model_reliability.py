from __future__ import annotations

import math

import pandas as pd


POWER_V4_RELIABILITY_COLUMNS = [
    "prior_games_bucket",
    "games",
    "ties",
    "winner_accuracy",
    "average_favorite_probability",
    "actual_favorite_result_rate",
    "calibration_gap",
    "brier_score",
    "log_loss",
]

PRIOR_GAMES_BUCKETS = [
    ("0 prior games", 0, 0),
    ("1-2 prior games", 1, 2),
    ("3-4 prior games", 3, 4),
    ("5+ prior games", 5, None),
]


def prior_games_bucket(minimum_prior_games: int) -> str:
    if minimum_prior_games <= 0:
        return "0 prior games"
    if minimum_prior_games <= 2:
        return "1-2 prior games"
    if minimum_prior_games <= 4:
        return "3-4 prior games"
    return "5+ prior games"


def build_power_v4_reliability_summary(comparison: pd.DataFrame) -> pd.DataFrame:
    """Summarize rolling Power v4 performance by pregame sample size."""
    required = {
        "actual_winner",
        "power_v4_correct",
        "power_v4_win_probability",
        "power_v4_min_prior_games",
    }
    missing = sorted(required - set(comparison.columns))
    if missing:
        raise ValueError(
            "Power v4 reliability summary is missing columns: " + ", ".join(missing)
        )

    frame = comparison.copy()
    frame["power_v4_win_probability"] = pd.to_numeric(
        frame["power_v4_win_probability"],
        errors="coerce",
    )
    frame["power_v4_min_prior_games"] = pd.to_numeric(
        frame["power_v4_min_prior_games"],
        errors="coerce",
    )
    frame = frame.dropna(
        subset=["power_v4_win_probability", "power_v4_min_prior_games"]
    )
    frame["favorite_result"] = frame["power_v4_correct"].astype(float)
    frame.loc[frame["actual_winner"].eq("Tie"), "favorite_result"] = 0.5

    rows = []
    for label, lower, upper in PRIOR_GAMES_BUCKETS:
        bucket = frame[frame["power_v4_min_prior_games"].ge(lower)]
        if upper is not None:
            bucket = bucket[bucket["power_v4_min_prior_games"].le(upper)]
        rows.append(_reliability_row(label, bucket))

    return pd.DataFrame(rows, columns=POWER_V4_RELIABILITY_COLUMNS)


def _reliability_row(label: str, bucket: pd.DataFrame) -> dict[str, object]:
    games = int(len(bucket))
    if games == 0:
        return {
            "prior_games_bucket": label,
            "games": 0,
            "ties": 0,
            "winner_accuracy": 0.0,
            "average_favorite_probability": 0.0,
            "actual_favorite_result_rate": 0.0,
            "calibration_gap": 0.0,
            "brier_score": 0.0,
            "log_loss": 0.0,
        }

    probabilities = bucket["power_v4_win_probability"].astype(float)
    results = bucket["favorite_result"].astype(float)
    non_ties = bucket[~bucket["actual_winner"].eq("Tie")]
    winner_accuracy = (
        float(non_ties["power_v4_correct"].astype(bool).mean())
        if not non_ties.empty
        else 0.0
    )
    average_probability = float(probabilities.mean())
    actual_result_rate = float(results.mean())
    clipped = probabilities.clip(1e-6, 1.0 - 1e-6)
    log_loss = float(
        -(
            results * clipped.map(math.log)
            + (1.0 - results) * (1.0 - clipped).map(math.log)
        ).mean()
    )
    return {
        "prior_games_bucket": label,
        "games": games,
        "ties": int(bucket["actual_winner"].eq("Tie").sum()),
        "winner_accuracy": winner_accuracy,
        "average_favorite_probability": average_probability,
        "actual_favorite_result_rate": actual_result_rate,
        "calibration_gap": actual_result_rate - average_probability,
        "brier_score": float(((probabilities - results) ** 2).mean()),
        "log_loss": log_loss,
    }
