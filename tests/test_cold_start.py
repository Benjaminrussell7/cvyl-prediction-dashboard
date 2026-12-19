from __future__ import annotations

import pandas as pd
import pytest

from cvyl_scraper.cold_start import (
    build_cold_start_forecasts,
    build_cold_start_predictions,
    build_previous_season_ratings,
    early_weight,
    faster_rating,
    run_cold_start_experiment,
    score_probabilities,
    weak_prior_adjustment,
)


def _game(
    game_id: str, date: str, home: str = "Avon", away: str = "Granby",
    home_score: int | None = 9, away_score: int | None = 2,
    *, season: int = 2027, division: str = "U12 Boys",
) -> dict:
    return {
        "game_id": game_id, "game_date": date, "game_time": None,
        "season": season, "division": division, "home_team": home, "away_team": away,
        "home_score": home_score, "away_score": away_score,
        "status": "completed" if home_score is not None and away_score is not None else "scheduled",
    }


def _previous_games() -> pd.DataFrame:
    return pd.DataFrame([
        _game(f"old{i}", f"2026-05-0{i}", season=2026)
        for i in range(1, 5)
    ])


def test_prior_weight_is_small_capped_symmetric_and_expires() -> None:
    assert weak_prior_adjustment(100.0, 0) == 1.0
    assert weak_prior_adjustment(-100.0, 0) == -1.0
    assert weak_prior_adjustment(2.5, 0) == pytest.approx(0.5)
    assert weak_prior_adjustment(2.5, 2) == pytest.approx(0.3)
    assert weak_prior_adjustment(100.0, 5) == 0.0
    assert early_weight(8) == 0.0
    assert faster_rating(2.0, 1) > 2.0
    assert faster_rating(-2.0, 1) == -faster_rating(2.0, 1)
    assert faster_rating(2.0, 5) == 2.0


def test_prior_matches_only_previous_season_division_and_sufficient_games() -> None:
    target = pd.DataFrame([_game("new", "2027-04-01", away="New Team")])
    wrong_group = [
        _game(f"wrong{i}", f"2026-05-0{i}", "New Team", "Other",
              season=2026, division="U14 Boys")
        for i in range(1, 5)
    ]
    short_history = [_game("short", "2026-05-01", "New Team", "Other", season=2026)]
    wrong_year = [
        _game(f"stale{i}", f"2025-05-0{i}", "New Team", "Other", season=2025)
        for i in range(1, 5)
    ]
    prior = pd.concat([_previous_games(), pd.DataFrame(wrong_group + short_history + wrong_year)])
    ratings = build_previous_season_ratings(target, prior)
    assert set(ratings) == {"avon", "granby"}
    assert ratings["avon"] > 0 > ratings["granby"]
    row = build_cold_start_predictions(target, prior).iloc[0]
    assert row["home_previous_rating"] > 0
    assert pd.isna(row["away_previous_rating"])
    assert row["away_prior_adjustment"] == 0
    assert row["power_v4_home_probability"] == 0.5
    assert row["weak_prior_home_probability"] > 0.5


def test_misdated_prior_results_cannot_leak_into_target_season() -> None:
    target = pd.DataFrame([_game("new", "2027-04-01")])
    prior = _previous_games()
    prior.loc[0, "game_date"] = "2027-04-01"
    with pytest.raises(ValueError, match="strictly before"):
        build_previous_season_ratings(target, prior)


def test_prior_season_does_not_inflate_current_game_counts() -> None:
    target = pd.DataFrame([
        _game(f"new{i}", f"2027-04-0{i}") for i in range(1, 8)
    ])
    predictions = build_cold_start_predictions(target, _previous_games())
    assert predictions["home_prior_games"].tolist() == list(range(7))
    assert predictions["away_prior_games"].tolist() == list(range(7))
    assert predictions.iloc[0]["home_prior_adjustment"] > 0
    established = predictions[predictions["min_prior_games"].ge(5)]
    assert established["home_prior_adjustment"].eq(0).all()
    assert established["away_prior_adjustment"].eq(0).all()
    for column in ["weak_prior_home_probability", "cautious_home_probability", "faster_home_probability"]:
        pd.testing.assert_series_equal(
            established[column], established["power_v4_home_probability"], check_names=False,
        )


def test_same_day_and_future_scores_cannot_change_pregame_predictions() -> None:
    target = pd.DataFrame([
        _game("a", "2027-04-01"),
        _game("b", "2027-04-01", "Avon", "Other"),
        _game("c", "2027-04-02"),
    ])
    original = build_cold_start_predictions(target, _previous_games())
    target.loc[target["game_id"].isin(["a", "b", "c"]), ["home_score", "away_score"]] = [0, 15]
    changed = build_cold_start_predictions(target, _previous_games())
    probability_columns = [col for col in original if col.endswith("_home_probability")]
    pd.testing.assert_frame_equal(original.loc[:1, probability_columns], changed.loc[:1, probability_columns])


def test_no_previous_season_is_explicit_and_unseen_teams_remain_neutral() -> None:
    target = pd.DataFrame([_game("new", "2027-04-01")])
    predictions, summary = run_cold_start_experiment(target)
    assert predictions.filter(like="_home_probability").iloc[0].eq(0.5).all()
    assert "weak_prior" not in set(summary["model"])
    baseline = summary[(summary["bucket"] == "all games") & (summary["model"] == "power_v4")].iloc[0]
    assert baseline["winner_accuracy"] == 0.5
    assert baseline["pick_coverage"] == 0


def test_probability_metrics_do_not_assign_neutral_games_to_home_team() -> None:
    data = pd.DataFrame({"actual_home_result": [1.0, 0.0, 0.5, 1.0], "p": [0.5, 0.5, 0.5, 0.8]})
    score = score_probabilities(data, "p")
    assert score["winner_accuracy"] == pytest.approx(2.0 / 3.0)
    assert score["pick_coverage"] == pytest.approx(1.0 / 3.0)
    assert score["ties"] == 1
    assert score["brier_score"] == pytest.approx((0.25 + 0.25 + 0.0 + 0.04) / 4)


def test_dated_forecasts_ignore_same_day_and_later_results_and_stale_schedule() -> None:
    target = pd.DataFrame([
        _game("known", "2027-04-01"),
        _game("same_day", "2027-04-02"),
        _game("future", "2027-04-03"),
        _game("stale", "2027-04-01", home_score=None, away_score=None),
        _game("next", "2027-04-02", home_score=None, away_score=None),
        _game("later", "2027-04-04", home_score=None, away_score=None),
    ])
    first = build_cold_start_forecasts(target, _previous_games(), as_of="2027-04-02")
    target.loc[target["game_id"].isin(["same_day", "future"]), ["home_score", "away_score"]] = [0, 15]
    second = build_cold_start_forecasts(target, _previous_games(), as_of="2027-04-02")
    pd.testing.assert_frame_equal(first, second)
    assert first["game_id"].tolist() == ["next", "later"]
    assert first["home_prior_games"].eq(1).all()
    assert first["away_prior_games"].eq(1).all()
    assert "actual_home_result" not in first.columns
    assert first["adaptive_v5_home_probability"].eq(first["power_v5_home_probability"]).all()


def test_preseason_scheduled_match_can_use_only_weak_prior() -> None:
    target = pd.DataFrame([_game("opener", "2027-04-01", home_score=None, away_score=None)])
    forecasts = build_cold_start_forecasts(target, _previous_games(), as_of="2027-03-31")
    row = forecasts.iloc[0]
    assert row["home_prior_games"] == row["away_prior_games"] == 0
    assert row["adaptive_v5_home_probability"] == row["power_v4_home_probability"] == 0.5
    assert row["weak_prior_home_probability"] > 0.5
    predictions, summary = run_cold_start_experiment(target, _previous_games())
    assert predictions.empty
    assert summary.empty
