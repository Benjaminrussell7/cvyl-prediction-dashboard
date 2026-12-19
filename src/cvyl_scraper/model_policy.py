"""Independent serving selections; frozen shadow evaluation is unaffected."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from cvyl_scraper.power_rating_context import find_power_rating_row, power_rating_value

DEFAULT_MODEL_POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "model_policy.yml"


@dataclass(frozen=True)
class ModelPolicy:
    probability_model: str = "power_v4"
    score_model: str = "current_formula"

    def __post_init__(self) -> None:
        if self.probability_model not in ("power_v4", "adaptive_v5"):
            raise ValueError(f"Unsupported probability model: {self.probability_model!r}")
        if self.score_model not in ("current_formula", "ridge_light_margin_current_total"):
            raise ValueError(f"Unsupported score model: {self.score_model!r}")

    @property
    def probability_label(self) -> str:
        return "Adaptive V5" if self.probability_model == "adaptive_v5" else "Power V4"


def load_model_policy(path: Path | None = None) -> ModelPolicy:
    """Read the shared policy on each operation; invalid configurations fail loudly."""
    with (path or DEFAULT_MODEL_POLICY_PATH).open(encoding="utf-8") as stream:
        values = yaml.safe_load(stream)
    if not isinstance(values, dict) or set(values) != {"probability_model", "score_model"}:
        raise ValueError("Model policy requires exactly probability_model and score_model.")
    return ModelPolicy(**values)


def rating_and_observed(row: pd.Series | None, policy: ModelPolicy) -> tuple[float | None, bool]:
    if policy.probability_model == "adaptive_v5":
        # V5 was calibrated on V4 ratings, not on legacy rating scales.
        if row is not None and "power_rating_v4" in row and power_rating_value(row[["power_rating_v4"]]) is not None:
            rating = float(row["power_rating_v4"])
        else:
            rating = None
    else:
        rating = power_rating_value(row)
    if rating is None:
        return None, False
    count = row.get("games_played", 1) if row is not None else 0
    return rating, bool(pd.notna(count) and float(count) > 0)


def serving_power_probability(
    team_a: str,
    team_b: str,
    power_ratings: pd.DataFrame | None,
    *,
    policy: ModelPolicy | None = None,
    scoring_environment_multiplier: float = 1.0,
) -> float:
    policy = policy or load_model_policy()
    a, observed_a = rating_and_observed(find_power_rating_row(power_ratings, team_a), policy)
    b, observed_b = rating_and_observed(find_power_rating_row(power_ratings, team_b), policy)
    if policy.probability_model == "power_v4":
        from cvyl_scraper.probability_calibration import calibrated_power_v4_probability

        if not (observed_a and observed_b):
            return 0.5
        return calibrated_power_v4_probability((float(a) - float(b)) * scoring_environment_multiplier)
    # Lazy import avoids the historical replay -> prediction import cycle.
    from cvyl_scraper.power_v5_challenger import adaptive_v5_probability

    if power_ratings is not None and not power_ratings.empty and "power_rating_v4" not in power_ratings:
        raise ValueError("Adaptive V5 requires current Power V4 ratings.")
    difference = ((float(a) if observed_a else 0.0) - (float(b) if observed_b else 0.0))
    return adaptive_v5_probability(difference * scoring_environment_multiplier, int(observed_a and observed_b))
