from __future__ import annotations

import pandas as pd
import pytest

from cvyl_scraper.modeling import build_team_games
from cvyl_scraper.prediction import _projected_goals
from cvyl_scraper.score_projection_lab import (
    BASELINE,
    FROZEN_SCORE_CANDIDATE,
    MODELS,
    SUMMARY_COLUMNS,
    build_score_forecasts,
    build_score_replay,
    build_score_snapshot,
    project_matchup_scores,
    run_score_experiment,
    run_score_shadow,
    score_from_total_margin,
    score_projection_metrics,
    select_score_candidate,
)


def _game(
    game_id: str, date: str, home: str = "Avon", away: str = "Granby",
    home_score: int | None = 9, away_score: int | None = 2,
) -> dict:
    return {
        "game_id": game_id, "game_date": date, "game_time": None, "season": 2026,
        "division": "U12 Boys", "home_team": home, "away_team": away,
        "home_score": home_score, "away_score": away_score,
        "status": "completed" if home_score is not None and away_score is not None else "scheduled",
    }


def _history() -> pd.DataFrame:
    return pd.DataFrame([
        _game("1", "2026-04-01", "Avon", "Granby", 9, 3),
        _game("2", "2026-04-02", "Avon", "Canton", 6, 9),
        _game("3", "2026-04-03", "Canton", "Granby", 10, 1),
    ])


def test_current_formula_matches_production_on_observed_teams() -> None:
    team_games = build_team_games(_history())
    snapshot = build_score_snapshot(team_games)
    result = project_matchup_scores(snapshot, "Avon", "Granby")[BASELINE]
    assert (result.home_goals, result.away_goals) == pytest.approx(
        _projected_goals("Avon", "Granby", team_games)
    )


def test_all_models_are_symmetric_nonnegative_and_coherent() -> None:
    snapshot = build_score_snapshot(build_team_games(_history()))
    projections = project_matchup_scores(snapshot, "Avon", "Granby")
    reversed_projections = project_matchup_scores(snapshot, "Granby", "Avon")
    assert tuple(projections) == MODELS
    for name, score in projections.items():
        reverse = reversed_projections[name]
        assert score.home_goals >= 0 and score.away_goals >= 0
        assert score.home_goals == pytest.approx(reverse.away_goals)
        assert score.away_goals == pytest.approx(reverse.home_goals)
        assert score.total == pytest.approx(reverse.total)
        assert score.margin == pytest.approx(-reverse.margin)
    for name in ("ridge_margin_current_total", "ridge_light_margin_current_total", "power_margin_current_total"):
        assert projections[name].total == pytest.approx(projections[BASELINE].total)
    power_diff = snapshot.power_ratings["Avon"] - snapshot.power_ratings["Granby"]
    assert projections["power_margin_current_total"].margin * power_diff >= 0


def test_unknown_teams_use_prior_league_mean_or_neutral_default() -> None:
    empty = build_score_snapshot(pd.DataFrame())
    assert all(
        score.home_goals == score.away_goals == 6.0
        for score in project_matchup_scores(empty, "New", "Other").values()
    )
    snapshot = build_score_snapshot(build_team_games(_history()))
    projections = project_matchup_scores(snapshot, "New", "Other")
    assert all(
        score.home_goals == pytest.approx(snapshot.league_goals)
        and score.away_goals == pytest.approx(snapshot.league_goals)
        for score in projections.values()
    )


def test_recombination_preserves_total_when_margin_is_infeasible() -> None:
    score = score_from_total_margin(7.0, 20.0)
    assert (score.home_goals, score.away_goals, score.total) == (7.0, 0.0, 7.0)
    assert score_from_total_margin(7.0, -20.0).margin == -7.0


def test_whole_date_replay_ignores_target_and_same_date_outcomes() -> None:
    games = pd.DataFrame([
        _game("a", "2026-04-01"),
        _game("b", "2026-04-01", "Avon", "Canton"),
        _game("c", "2026-04-02"),
    ])
    first = build_score_replay(games)
    games.loc[games["game_id"].isin(["a", "b", "c"]), ["home_score", "away_score"]] = [0, 19]
    second = build_score_replay(games)
    columns = ["game_id", "model", "projected_home_goals", "projected_away_goals", "home_prior_games"]
    pd.testing.assert_frame_equal(
        first.loc[first.game_id.isin(["a", "b"]), columns],
        second.loc[second.game_id.isin(["a", "b"]), columns],
    )
    assert first[first.game_id.eq("a")]["home_prior_games"].eq(0).all()
    assert first[first.game_id.eq("b")]["home_prior_games"].eq(0).all()
    assert first[first.game_id.eq("c")]["home_prior_games"].eq(2).all()


def test_selection_does_not_accept_margin_only_improvement_with_worse_totals() -> None:
    summary = pd.DataFrame([
        {"model": BASELINE, "team_goals_mae": 3.0, "margin_mae": 5.0, "total_goals_mae": 4.0},
        {"model": "bad_total", "team_goals_mae": 2.0, "margin_mae": 3.0, "total_goals_mae": 4.1},
        {"model": "balanced", "team_goals_mae": 2.8, "margin_mae": 4.5, "total_goals_mae": 4.0},
    ]).assign(scope="all")
    assert select_score_candidate(summary) == "balanced"


def test_holdout_outcomes_cannot_change_selected_candidate_or_development() -> None:
    games = pd.DataFrame([
        _game(f"g{i}", f"2026-04-{i:02d}", "Avon", "Granby", 6 + i % 3, 2)
        for i in range(1, 10)
    ])
    first, summary, selected = run_score_experiment(games)
    holdout_ids = first.loc[first["window"].eq("holdout"), "game_id"].unique()
    games.loc[games["game_id"].isin(holdout_ids), ["home_score", "away_score"]] = [0, 20]
    second, other_summary, other_selected = run_score_experiment(games)
    assert other_selected == selected
    pd.testing.assert_frame_equal(
        summary[summary.window.eq("development")],
        other_summary[other_summary.window.eq("development")],
    )
    assert set(first.loc[first.window.eq("holdout"), "model"]) == {BASELINE, selected}
    assert first.loc[first.window.eq("development"), "game_date"].max() < first.loc[first.window.eq("holdout"), "game_date"].min()


def test_as_of_forecasts_ignore_cutoff_day_and_future_scores() -> None:
    games = pd.DataFrame([
        _game("past", "2026-04-01"),
        _game("cutoff", "2026-04-02"),
        _game("future", "2026-04-03"),
        _game("stale", "2026-04-01", home_score=None, away_score=None),
        _game("next", "2026-04-02", home_score=None, away_score=None),
    ])
    models = (BASELINE, FROZEN_SCORE_CANDIDATE)
    first = build_score_forecasts(games, as_of="2026-04-02", models=models)
    games.loc[games["game_id"].isin(["cutoff", "future"]), ["home_score", "away_score"]] = [2, 20]
    changed = build_score_forecasts(games, as_of="2026-04-02", models=models)
    pd.testing.assert_frame_equal(first, changed)
    assert first["game_id"].tolist() == ["next", "next"]
    assert first["home_prior_games"].eq(1).all()
    assert "actual_home_goals" not in first
    assert first["projected_total_goals"].iloc[0] == pytest.approx(first["projected_total_goals"].iloc[1])


def test_frozen_shadow_does_not_select_again() -> None:
    replay, summary = run_score_shadow(_history(), FROZEN_SCORE_CANDIDATE)
    assert set(replay["model"]) == {BASELINE, FROZEN_SCORE_CANDIDATE}
    assert set(summary["window"]) == {"shadow"}


def test_preseason_shadow_has_readable_empty_summary_and_scheduled_forecast() -> None:
    games = pd.DataFrame([
        _game("opener", "2026-04-01", home_score=None, away_score=None)
    ])
    replay, summary = run_score_shadow(games, FROZEN_SCORE_CANDIDATE)
    assert replay.empty and summary.empty
    assert list(summary.columns) == SUMMARY_COLUMNS
    forecasts = build_score_forecasts(games, as_of="2026-03-31", models=(BASELINE, FROZEN_SCORE_CANDIDATE))
    assert forecasts["projected_home_goals"].eq(6.0).all()
    assert forecasts["projected_away_goals"].eq(6.0).all()


def test_score_error_metrics_are_per_team_and_preserve_margin_sign() -> None:
    rows = pd.DataFrame({
        "projected_home_goals": [6.0], "projected_away_goals": [3.0],
        "actual_home_goals": [7.0], "actual_away_goals": [4.0],
        "projected_margin": [3.0], "power_v4_rating_difference": [2.0],
    })
    result = score_projection_metrics(rows)
    assert result["team_goals_mae"] == 1.0
    assert result["margin_mae"] == 0.0
    assert result["total_goals_mae"] == 2.0
    assert result["total_goals_bias"] == -2.0
    assert result["power_favorite_agreement"] == 1.0


def test_score_experiments_reject_mixed_seasons() -> None:
    mixed = _history()
    mixed.loc[0, "season"] = 2025
    with pytest.raises(ValueError, match="one known season and division"):
        build_score_replay(mixed)
