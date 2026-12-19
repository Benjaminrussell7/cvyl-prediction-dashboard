from __future__ import annotations

import pandas as pd
import pytest

from cvyl_scraper.prediction import (
    elo_win_probability,
    format_matchup_prediction,
    predict_matchup,
)
from cvyl_scraper.probability_calibration import calibrated_power_v4_probability
from cvyl_scraper.model_policy import ModelPolicy
from cvyl_scraper.power_v5_challenger import adaptive_v5_probability


def test_elo_win_probability_equal_ratings_is_about_even() -> None:
    assert elo_win_probability(1500, 1500) == 0.5


def test_predict_matchup_favors_stronger_team() -> None:
    ratings = pd.DataFrame(
        [
            {"team": "West Hartford 12U Gold", "elo": 1600.0, "games_played": 8},
            {"team": "Canton 12U", "elo": 1450.0, "games_played": 8},
        ]
    )
    team_games = pd.DataFrame(
        [
            _team_game("West Hartford 12U Gold", 12, 4),
            _team_game("West Hartford 12U Gold", 10, 6),
            _team_game("Canton 12U", 5, 11),
            _team_game("Canton 12U", 6, 10),
        ]
    )

    prediction = predict_matchup("West Hartford 12U Gold", "Canton 12U", ratings, team_games)

    assert prediction.predicted_winner == "West Hartford 12U Gold"
    assert prediction.win_probability > 0.5
    assert prediction.team_a_win_probability > prediction.team_b_win_probability
    assert prediction.elo_difference == 150.0
    assert prediction.projected_margin > 0
    assert prediction.projected_spread.startswith("West Hartford 12U Gold by")
    assert 0 < prediction.hybrid_win_probability_team_a < 1
    assert 0 < prediction.hybrid_win_probability_team_b < 1


def test_predict_matchup_output_is_deterministic() -> None:
    ratings = pd.DataFrame(
        [
            {"team": "Avon 12U", "elo": 1525.0, "games_played": 8},
            {"team": "Granby 12U", "elo": 1490.0, "games_played": 8},
        ]
    )
    team_games = pd.DataFrame(
        [
            _team_game("Avon 12U", 8, 5),
            _team_game("Avon 12U", 10, 7),
            _team_game("Granby 12U", 6, 8),
            _team_game("Granby 12U", 7, 9),
        ]
    )

    first = predict_matchup("Avon 12U", "Granby 12U", ratings, team_games)
    second = predict_matchup("Avon 12U", "Granby 12U", ratings, team_games)

    assert first == second
    assert format_matchup_prediction(first) == format_matchup_prediction(second)


def test_predict_matchup_total_goals_is_numeric_and_reasonable() -> None:
    ratings = pd.DataFrame(
        [
            {"team": "Avon 12U", "elo": 1525.0, "games_played": 8},
            {"team": "Granby 12U", "elo": 1490.0, "games_played": 8},
        ]
    )
    team_games = pd.DataFrame(
        [
            _team_game("Avon 12U", 8, 5),
            _team_game("Avon 12U", 10, 7),
            _team_game("Granby 12U", 6, 8),
            _team_game("Granby 12U", 7, 9),
            _team_game("Avon 12U", None, None, status="scheduled"),
        ]
    )

    prediction = predict_matchup("Avon 12U", "Granby 12U", ratings, team_games)

    assert isinstance(prediction.projected_total_goals, float)
    assert 0 < prediction.projected_total_goals < 40
    assert prediction.projected_total_goals == 15.0


def test_predict_matchup_high_confidence_has_no_warning() -> None:
    prediction = predict_matchup(
        "Avon 12U",
        "Granby 12U",
        _ratings(6, 6),
        _team_games_for_prediction(),
    )

    assert prediction.confidence_level == "High"
    assert prediction.confidence_warning is None
    assert "Confidence: High" in format_matchup_prediction(prediction)
    assert "Warning:" not in format_matchup_prediction(prediction)


def test_predict_matchup_includes_sos_when_available() -> None:
    prediction = predict_matchup(
        "Avon 12U",
        "Granby 12U",
        _ratings(5, 6),
        _team_games_for_prediction(),
        pd.DataFrame(
            [
                {
                    "team": "Avon 12U",
                    "games_played": 5,
                    "average_opponent_elo": 1510.0,
                    "opponent_count": 4,
                    "sos_rank": 2,
                },
                {
                    "team": "Granby 12U",
                    "games_played": 6,
                    "average_opponent_elo": 1490.0,
                    "opponent_count": 5,
                    "sos_rank": 4,
                },
            ]
        ),
    )

    output = format_matchup_prediction(prediction)

    assert prediction.team_a_sos == 1510.0
    assert prediction.team_b_sos_rank == 4
    assert "Avon 12U SOS: 1510.0 opponent ELO (rank 2)" in output


def test_predict_matchup_includes_power_v2_context_when_available() -> None:
    prediction = predict_matchup(
        "Avon 12U",
        "Granby 12U",
        _ratings(5, 6),
        _team_games_for_prediction(),
        policy=ModelPolicy("power_v4"),
        power_v2=pd.DataFrame(
            [
                {
                    "team": "Avon 12U",
                    "power_rating_v2": 3.25,
                    "power_rank_v2": 2,
                },
                {
                    "team": "Granby 12U",
                    "power_rating_v2": 1.10,
                    "power_rank_v2": 5,
                },
            ]
        ),
    )

    output = format_matchup_prediction(prediction)

    assert prediction.team_a_power_v2 == 3.25
    assert prediction.team_b_power_rank_v2 == 5
    assert prediction.power_v2_predicted_winner == "Avon 12U"
    assert prediction.power_v2_win_probability_team_a > prediction.power_v2_win_probability_team_b
    assert prediction.hybrid_predicted_winner == "Avon 12U"
    assert prediction.hybrid_win_probability_team_a > prediction.hybrid_win_probability_team_b
    assert prediction.hybrid_model_edge > 0
    assert "Avon 12U Power Rating: 3.25 (rank 2)" in output
    assert "Power Rating prediction:" in output
    assert "Hybrid prediction:" in output


def test_predict_matchup_resolves_known_scheduled_team_aliases() -> None:
    ratings = pd.DataFrame(
        [
            {"team": "Minnechaug 12U", "elo": 1550.0, "games_played": 6},
            {"team": "Somers 12U Red", "elo": 1480.0, "games_played": 6},
        ]
    )
    team_games = pd.DataFrame(
        [
            _team_game("Minnechaug 12U", 9, 5),
            _team_game("Minnechaug 12U", 8, 6),
            _team_game("Somers 12U Red", 5, 9),
            _team_game("Somers 12U Red", 6, 8),
        ]
    )

    prediction = predict_matchup("Minnechaug", "Somers Red", ratings, team_games)

    assert prediction.team_a == "Minnechaug"
    assert prediction.team_b == "Somers Red"
    assert prediction.team_a_elo == 1550.0
    assert prediction.team_b_elo == 1480.0
    assert prediction.projected_total_goals > 0


def test_predict_matchup_hybrid_responds_to_stronger_team() -> None:
    prediction = predict_matchup(
        "Avon 12U",
        "Granby 12U",
        pd.DataFrame(
            [
                {"team": "Avon 12U", "elo": 1550.0, "games_played": 6},
                {"team": "Granby 12U", "elo": 1450.0, "games_played": 6},
            ]
        ),
        _team_games_for_prediction(),
        power_v2=pd.DataFrame(
            [
                {"team": "Avon 12U", "power_rating_v2": 2.0, "power_rank_v2": 2},
                {"team": "Granby 12U", "power_rating_v2": -1.0, "power_rank_v2": 8},
            ]
        ),
    )

    assert prediction.hybrid_predicted_winner == "Avon 12U"
    assert prediction.hybrid_win_probability_team_a > 0.5


@pytest.mark.parametrize("model, expected", [
    ("power_v4", calibrated_power_v4_probability(-6.0)),
    ("adaptive_v5", adaptive_v5_probability(-6.0, 6)),
])
def test_current_power_rating_precedes_v2_and_agrees_with_calibration(model, expected) -> None:
    current = pd.DataFrame([
        {"team": "Avon 12U", "power_rating_v4": -3.0, "power_rating_v3_recency": 4.0},
        {"team": "Granby 12U", "power_rating_v4": 3.0, "power_rating_v3_recency": -4.0},
    ])
    legacy = pd.DataFrame([
        {"team": "Avon 12U", "power_rating_v2": 3.0, "power_rank_v2": 1},
        {"team": "Granby 12U", "power_rating_v2": -3.0, "power_rank_v2": 2},
    ])
    prediction = predict_matchup(
        "Avon 12U", "Granby 12U", _ratings(6, 6), _team_games_for_prediction(),
        power_v2=legacy, power_ratings=current, policy=ModelPolicy(model),
    )
    assert prediction.current_power_rating_team_a == -3.0
    assert prediction.current_power_probability_team_a == pytest.approx(expected)
    assert prediction.hybrid_uses_power_rating
    assert prediction.hybrid_predicted_winner == "Granby 12U"
    assert "Granby 12U Power Rating: 3.00" in format_matchup_prediction(prediction)


@pytest.mark.parametrize("model, expected", [
    ("power_v4", 0.5),
    ("adaptive_v5", adaptive_v5_probability(9.0, 0)),
])
def test_missing_power_does_not_invent_a_hybrid_edge(model, expected) -> None:
    current = pd.DataFrame([{"team": "Avon 12U", "power_rating_v4": 9.0}])
    prediction = predict_matchup(
        "Avon 12U", "Granby 12U", _ratings(6, 6), _team_games_for_prediction(),
        power_ratings=current, policy=ModelPolicy(model),
    )
    assert prediction.current_power_probability_team_a == pytest.approx(expected)
    assert not prediction.hybrid_uses_power_rating
    assert prediction.hybrid_win_probability_team_a == prediction.team_a_win_probability
    assert "Granby 12U Power Rating: unrated" in format_matchup_prediction(prediction)


def test_predict_matchup_medium_confidence_has_warning() -> None:
    prediction = predict_matchup(
        "Avon 12U",
        "Granby 12U",
        _ratings(4, 5),
        _team_games_for_prediction(),
    )

    assert prediction.confidence_level == "Medium"
    assert prediction.confidence_warning is not None
    assert "Warning:" in format_matchup_prediction(prediction)


def test_predict_matchup_five_games_remains_medium_confidence() -> None:
    prediction = predict_matchup(
        "Avon 12U",
        "Granby 12U",
        _ratings(5, 8),
        _team_games_for_prediction(),
    )

    assert prediction.confidence_level == "Medium"
    assert prediction.confidence_warning is not None


def test_predict_matchup_low_confidence_has_warning() -> None:
    prediction = predict_matchup(
        "Avon 12U",
        "Granby 12U",
        _ratings(2, 8),
        _team_games_for_prediction(),
    )

    assert prediction.confidence_level == "Low"
    assert prediction.confidence_warning is not None
    assert "Small sample size" in prediction.confidence_warning


def _team_game(
    team: str,
    points_for: int | None,
    points_against: int | None,
    *,
    status: str = "completed",
) -> dict[str, object]:
    return {
        "team": team,
        "points_for": points_for,
        "points_against": points_against,
        "status": status,
    }


def _ratings(team_a_games_played: int, team_b_games_played: int) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"team": "Avon 12U", "elo": 1525.0, "games_played": team_a_games_played},
            {"team": "Granby 12U", "elo": 1490.0, "games_played": team_b_games_played},
        ]
    )


def _team_games_for_prediction() -> pd.DataFrame:
    return pd.DataFrame(
        [
            _team_game("Avon 12U", 8, 5),
            _team_game("Avon 12U", 10, 7),
            _team_game("Granby 12U", 6, 8),
            _team_game("Granby 12U", 7, 9),
        ]
    )
