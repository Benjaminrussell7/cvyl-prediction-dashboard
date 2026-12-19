from __future__ import annotations

import pandas as pd
import pytest

from cvyl_scraper.power_v5_challenger import (
    PROBABILITY_CANDIDATES,
    SHADOW_CANDIDATE,
    SHADOW_MARGIN_MULTIPLIER,
    build_pregame_rows,
    candidate_probability,
    run_experiment,
    run_frozen_shadow,
    split_chronologically,
)


def test_pregame_ratings_exclude_same_day_results() -> None:
    games = pd.DataFrame(
        [
            _game("g1", "2026-04-01", "Avon", "Canton", 10, 4),
            _game("g2", "2026-04-01", "Avon", "Granby", 9, 3),
            _game("g3", "2026-04-02", "Avon", "Canton", 6, 5),
        ]
    )
    original = build_pregame_rows(games).set_index("game_id")
    assert original.loc["g1", "home_prior_games"] == 0
    assert original.loc["g2", "home_prior_games"] == 0
    assert original.loc["g2", "rating_difference"] == 0.0
    assert original.loc["g3", "home_prior_games"] == 2
    assert original.loc["g3", "away_prior_games"] == 1

    # Changing a target result cannot change its own rating or another game
    # on the same date, though later dates may change.
    games.loc[games["game_id"].eq("g1"), "home_score"] = 0
    changed = build_pregame_rows(games).set_index("game_id")
    assert changed.loc["g1", "rating_difference"] == original.loc["g1", "rating_difference"]
    assert changed.loc["g2", "rating_difference"] == original.loc["g2", "rating_difference"]


def test_split_keeps_whole_dates_together() -> None:
    pregame = pd.DataFrame({"game_date": pd.to_datetime(["2026-04-01"] * 2 + ["2026-04-02"] * 3 + ["2026-04-03"] * 2)})
    development, holdout = split_chronologically(pregame)
    assert len(development) + len(holdout) == len(pregame)
    assert development["game_date"].max() < holdout["game_date"].min()


def test_age_aware_candidate_preserves_early_season_probability() -> None:
    champion = PROBABILITY_CANDIDATES[0]
    challenger = next(candidate for candidate in PROBABILITY_CANDIDATES if candidate.name == "age_aware_scale_2_0")
    assert candidate_probability(3.0, 2, challenger) == pytest.approx(candidate_probability(3.0, 2, champion))
    assert candidate_probability(3.0, 3, challenger) > candidate_probability(3.0, 3, champion)
    assert candidate_probability(-3.0, 3, challenger) == pytest.approx(1.0 - candidate_probability(3.0, 3, challenger))


def test_holdout_outcomes_cannot_change_selected_candidate() -> None:
    games = pd.DataFrame(
        [
            _game(f"g{index}", f"2026-04-{index:02d}", "Avon", "Canton", 10, 4)
            for index in range(1, 10)
        ]
    )
    predictions, _, _ = run_experiment(games)
    selected = predictions["selected_candidate"].iloc[0]
    holdout_ids = set(predictions.loc[predictions["window"].eq("holdout"), "game_id"])
    games.loc[games["game_id"].isin(holdout_ids), ["home_score", "away_score"]] = [0, 10]
    changed_predictions, _, _ = run_experiment(games)
    assert changed_predictions["selected_candidate"].iloc[0] == selected
    assert changed_predictions["selected_margin_multiplier"].iloc[0] == predictions["selected_margin_multiplier"].iloc[0]


def test_shadow_uses_frozen_parameters_even_on_a_single_game_date() -> None:
    games = pd.DataFrame([_game("g1", "2026-04-01", "Avon", "Canton", 10, 4)])
    predictions, summary = run_frozen_shadow(games)
    assert SHADOW_CANDIDATE.scale == 2.0
    assert SHADOW_CANDIDATE.max_probability == 0.90
    assert SHADOW_MARGIN_MULTIPLIER == 1.5
    assert summary["candidate"].tolist() == ["power_v4", "power_v5_shadow"]
    assert predictions["power_v5_home_probability"].iloc[0] == 0.5


def _game(game_id: str, date: str, home: str, away: str, home_score: int, away_score: int) -> dict[str, object]:
    return {
        "game_id": game_id,
        "game_date": date,
        "game_time": None,
        "home_team": home,
        "away_team": away,
        "home_score": home_score,
        "away_score": away_score,
        "status": "completed",
    }
