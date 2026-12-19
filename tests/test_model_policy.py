from pathlib import Path

import pandas as pd
import pytest

from cvyl_scraper.model_policy import ModelPolicy, load_model_policy, serving_power_probability
from cvyl_scraper.power_v5_challenger import adaptive_v5_probability


def test_2027_config_uses_approved_champion_and_unchanged_score_model():
    assert load_model_policy() == ModelPolicy(probability_model="adaptive_v5")


@pytest.mark.parametrize("contents", [
    "probability_model: typo\nscore_model: current_formula\n",
    "probability_model: power_v4\nscore_model: typo\n",
    "probability_model: adaptive_v5\n",
    "[]\n",
])
def test_invalid_config_fails_closed(tmp_path: Path, contents: str):
    path = tmp_path / "model_policy.yml"
    path.write_text(contents)
    with pytest.raises(ValueError):
        load_model_policy(path)


def test_adaptive_cold_start_and_legacy_rating_handling():
    power = pd.DataFrame([
        {"team": "Avon", "power_rating_v4": 4.0, "games_played": 2},
        {"team": "Granby", "power_rating_v4": 5.0, "games_played": 0},
    ])
    v5 = ModelPolicy(probability_model="adaptive_v5")
    assert serving_power_probability("Avon", "Granby", power, policy=v5) == adaptive_v5_probability(4.0, 0)
    assert serving_power_probability("RHAM", "Simsbury", power, policy=v5) == 0.5
    assert serving_power_probability("Avon", "Granby", power, policy=ModelPolicy()) == 0.5
    legacy = power.rename(columns={"power_rating_v4": "power_rating_v3_recency"})
    with pytest.raises(ValueError, match="requires current Power V4"):
        serving_power_probability("Avon", "Granby", legacy, policy=v5)
