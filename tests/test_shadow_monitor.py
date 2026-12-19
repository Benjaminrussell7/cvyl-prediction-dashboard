from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from cvyl_scraper.shadow_monitor import (
    FORECAST_COLUMNS,
    POLICY_VERSION,
    PROBABILITY_MODELS,
    SNAPSHOT_COLUMNS,
    build_replay_forecasts,
    build_scheduled_forecasts,
    capture_snapshot,
    join_results,
    read_snapshots,
    review_candidates,
    summarize_monitor,
    validate_snapshots,
)


def _game(
    game_id: str, date: str, home: str = "Avon", away: str = "Granby",
    *, scores: tuple[int, int] | None = None, season: int = 2027,
) -> dict:
    return {
        "game_id": game_id, "game_date": date, "game_time": None,
        "home_team": home, "away_team": away, "season": season, "division": "U12 Boys",
        "home_score": scores[0] if scores else None,
        "away_score": scores[1] if scores else None,
        "status": "completed" if scores else "scheduled",
    }


def _clock(day: int, hour: int = 14) -> datetime:
    return datetime(2027, 4, day, hour, tzinfo=timezone.utc)


def test_snapshot_is_immutable_and_uses_real_local_capture_date(tmp_path) -> None:
    games = pd.DataFrame([
        _game("past", "2027-04-01", scores=(8, 2)),
        _game("same_day", "2027-04-02"),
        _game("future", "2027-04-04"),
    ])
    path, count = capture_snapshot(games, None, tmp_path, captured_at=_clock(2))
    assert path is not None and count == 1
    original = path.read_bytes()
    snapshot = read_snapshots(tmp_path)
    assert snapshot["game_id"].tolist() == ["future"]
    assert snapshot["capture_date"].tolist() == ["2027-04-02"]
    assert snapshot["policy_version"].tolist() == [POLICY_VERSION]
    assert snapshot["home_prior_games"].tolist() == [1]
    games.loc[games["game_id"].eq("past"), ["home_score", "away_score"]] = [0, 20]
    same_path, count = capture_snapshot(games, None, tmp_path, captured_at=_clock(2, 20))
    assert same_path == path and count == 0 and path.read_bytes() == original


def test_capture_uses_eastern_day_and_never_backfills_2026(tmp_path) -> None:
    games = pd.DataFrame([_game("tomorrow", "2027-04-03")])
    # 01:00 UTC April 3 is still April 2 Eastern.
    path, count = capture_snapshot(games, None, tmp_path, captured_at=_clock(3, 1))
    assert count == 1 and path.name == "forecasts_2027-04-02.csv"
    historical = games.assign(season=2026, game_date="2026-04-03")
    with pytest.raises(ValueError, match="current live season"):
        capture_snapshot(
            historical, None, tmp_path,
            captured_at=datetime(2026, 4, 2, 14, tzinfo=timezone.utc),
        )


def test_forecast_uses_actual_serving_neutral_rule_for_unseen_team() -> None:
    games = pd.DataFrame([
        _game("past", "2027-04-01", scores=(10, 1)),
        _game("next", "2027-04-04", away="New Team"),
    ])
    row = build_scheduled_forecasts(games, None, as_of="2027-04-02").iloc[0]
    assert row["home_prior_games"] == 1 and row["away_prior_games"] == 0
    assert row["power_v4_serving_probability"] == 0.5
    assert row["power_v4_home_probability"] > 0.5
    assert not row["prior_active"]


def test_latest_before_game_snapshot_is_used_and_same_date_results_excluded(tmp_path) -> None:
    games = pd.DataFrame([
        _game("target", "2027-04-05"),
        _game("early", "2027-04-01", scores=(8, 2)),
        _game("later", "2027-04-03"),
    ])
    capture_snapshot(games, None, tmp_path, captured_at=_clock(2))
    games.loc[games["game_id"].eq("later"), ["status", "home_score", "away_score"]] = ["completed", 9, 2]
    capture_snapshot(games, None, tmp_path, captured_at=_clock(4))
    games.loc[games["game_id"].eq("target"), ["status", "home_score", "away_score"]] = ["completed", 12, 4]
    forecasts = read_snapshots(tmp_path)
    same_day, _ = join_results(forecasts, games, as_of="2027-04-05", prospective=True)
    assert "target" not in set(same_day["game_id"])
    matched, coverage = join_results(forecasts, games, as_of="2027-04-06", prospective=True)
    target = matched[matched["game_id"].eq("target")].iloc[0]
    assert target["capture_date"] == "2027-04-04"
    assert target["home_prior_games"] == 2
    assert target["actual_home_result"] == 1.0
    assert coverage["matched_forecasts"] == 2 and coverage["unmatched_games"] == 1


def test_changed_matchup_identity_is_not_scored(tmp_path) -> None:
    games = pd.DataFrame([_game("target", "2027-04-05")])
    capture_snapshot(games, None, tmp_path, captured_at=_clock(4))
    games.loc[0, ["away_team", "status", "home_score", "away_score"]] = ["Other", "completed", 3, 2]
    rows, coverage = join_results(read_snapshots(tmp_path), games, as_of="2027-04-06", prospective=True)
    assert rows.empty
    assert coverage["identity_mismatches"] == 1
    assert coverage["coverage"] == 0.0


def test_invalid_snapshot_timestamps_and_duplicate_ids_are_rejected(tmp_path) -> None:
    games = pd.DataFrame([_game("target", "2027-04-05")])
    capture_snapshot(games, None, tmp_path, captured_at=_clock(4))
    snapshots = read_snapshots(tmp_path)
    with pytest.raises(ValueError, match="Duplicate game/date"):
        validate_snapshots(pd.concat([snapshots, snapshots]))
    with pytest.raises(ValueError, match="timestamp"):
        validate_snapshots(snapshots.assign(capture_date="2027-04-05"))
    with pytest.raises(ValueError, match="policy versions"):
        validate_snapshots(snapshots.assign(policy_version="changed"))


def test_replay_joins_same_games_and_is_diagnostic_only() -> None:
    games = pd.DataFrame([
        _game("a", "2026-04-01", scores=(8, 2), season=2026),
        _game("b", "2026-04-02", scores=(9, 4), season=2026),
        _game("c", "2026-04-03", scores=(1, 7), season=2026),
    ])
    replay = build_replay_forecasts(games, None, as_of="2026-04-03")
    rows, coverage = join_results(replay, games, as_of="2026-04-03", prospective=False)
    assert rows["game_id"].tolist() == ["a", "b"]
    assert coverage["coverage"] == 1.0
    summary = summarize_monitor(rows, evidence="retrospective")
    assert set(summary["evidence"]) == {"retrospective"}
    assert set(summary["period"]) == {"season", "2026-03-30"}
    review = review_candidates(rows, coverage, evidence="retrospective", as_of="2026-04-06")
    assert review["decision"].eq("historical_only").all()


def _review_sample() -> pd.DataFrame:
    """Synthetic perfect signal to test gates, never persisted as user data."""
    rows = []
    for week in pd.date_range("2027-04-05", periods=4, freq="7D"):
        for _ in range(30):
            row = {
                "week_start": week.date().isoformat(),
                "min_prior_games": 2, "prior_active": False,
                "actual_home_result": 1.0, "home_score": 7.0, "away_score": 3.0,
                "rating_difference": 1.0,
                "current_score_home": 4.0, "current_score_away": 3.0,
                "score_challenger_home": 6.0, "score_challenger_away": 3.0,
            }
            for column in PROBABILITY_MODELS.values():
                row[column] = 0.8
            row["power_v4_serving_probability"] = 0.55
            rows.append(row)
    return pd.DataFrame(rows)


def test_promotion_review_gates_require_actual_coverage_weeks_and_guardrails() -> None:
    sample = _review_sample()
    good = review_candidates(sample, {"coverage": 0.9}, evidence="prospective", as_of="2027-05-03")
    decisions = good.set_index("model")["decision"]
    assert decisions["power_v5"] == decisions["score_challenger"] == "review_candidate"
    assert decisions["weak_prior"] == "collect_more"
    low_coverage = review_candidates(sample, {"coverage": 0.79}, evidence="prospective", as_of="2027-05-03")
    assert low_coverage["decision"].eq("insufficient_coverage").all()
    identity_review = review_candidates(
        sample, {"coverage": 0.99, "identity_mismatches": 1},
        evidence="prospective", as_of="2027-05-03",
    )
    assert identity_review["decision"].eq("identity_review").all()
    unfinal_week = review_candidates(sample, {"coverage": 0.9}, evidence="prospective", as_of="2027-04-27")
    assert unfinal_week.set_index("model").loc["power_v5", "decision"] == "review_candidate"
    assert unfinal_week.set_index("model").loc["power_v5", "weeks"] == 3
    bad = sample.assign(power_v5_home_probability=0.1)
    bad_review = review_candidates(bad, {"coverage": 0.9}, evidence="prospective", as_of="2027-05-03")
    assert bad_review.set_index("model").loc["power_v5", "decision"] == "retain_v4"
    replay = review_candidates(sample, {"coverage": 1.0}, evidence="retrospective", as_of="2027-05-03")
    assert replay["decision"].eq("historical_only").all()


def test_no_locked_forecasts_cannot_qualify_for_promotion(tmp_path) -> None:
    games = pd.DataFrame([_game("a", "2027-04-01", scores=(7, 3))])
    snapshots = read_snapshots(tmp_path)
    assert list(snapshots.columns) == SNAPSHOT_COLUMNS
    rows, coverage = join_results(snapshots, games, as_of="2027-04-02", prospective=True)
    assert rows.empty and coverage["coverage"] == 0
    assert summarize_monitor(rows, evidence="prospective").empty
    review = review_candidates(rows, coverage, evidence="prospective", as_of="2027-04-02")
    assert review["decision"].eq("insufficient_coverage").all()


def test_capture_forecasts_do_not_use_same_day_or_future_results() -> None:
    games = pd.DataFrame([
        _game("earlier", "2027-04-01", scores=(8, 2)),
        _game("cutoff", "2027-04-02", scores=(10, 0)),
        _game("future", "2027-04-03", scores=(15, 1)),
        _game("target", "2027-04-04"),
    ])
    first = build_scheduled_forecasts(games, None, as_of="2027-04-02")
    games.loc[games["game_id"].isin(["cutoff", "future"]), ["home_score", "away_score"]] = [0, 20]
    changed = build_scheduled_forecasts(games, None, as_of="2027-04-02")
    pd.testing.assert_frame_equal(first, changed)
    assert list(first.columns) == FORECAST_COLUMNS
    assert first["home_prior_games"].tolist() == [1]


@pytest.mark.parametrize(
    "first,second,as_of,expected",
    [
        (19, 0, "2027-04-12", "collect_more"),
        (20, 0, "2027-04-11", "initial_review"),  # unfinished week counts for checkpoint
        (20, 19, "2027-04-19", "initial_review"),
        (20, 20, "2027-04-18", "initial_review"),  # second week not settled
        (20, 20, "2027-04-19", "review_candidate"),
        (40, 0, "2027-04-19", "initial_review"),  # not enough active weeks
    ],
)
def test_short_season_checkpoint_and_promotion_boundary(first, second, as_of, expected):
    sample = _review_sample()
    one = sample.iloc[:30].copy()
    one = pd.concat([one, one], ignore_index=True).iloc[:first]
    two = sample.iloc[30:30 + second]
    rows = pd.concat([one, two], ignore_index=True)
    review = review_candidates(rows, {"coverage": 1.0}, evidence="prospective", as_of=as_of).set_index("model")
    for model in ("power_v5", "adaptive_v5", "score_challenger"):
        assert review.loc[model, "decision"] == expected
        assert review.loc[model, "matched_games_to_date"] == first + second
        assert review.loc[model, "promotion_min_games"] == 40
        assert review.loc[model, "promotion_min_weeks"] == 2


def test_score_challenger_checkpoint_counts_only_previously_observed_teams():
    sample = _review_sample().iloc[:40].copy()
    sample.loc[sample.index[:21], "min_prior_games"] = 0
    review = review_candidates(sample, {"coverage": 1.0}, evidence="prospective", as_of="2027-04-19").set_index("model")
    assert review.loc["adaptive_v5", "decision"] == "review_candidate"
    assert review.loc["score_challenger", "decision"] == "collect_more"
    assert review.loc["score_challenger", "matched_games_to_date"] == 19


def test_active_v5_review_advises_retention_or_manual_rollback_without_mutating_policy():
    from cvyl_scraper.model_policy import load_model_policy

    policy = load_model_policy()
    sample = _review_sample()
    options = {"evidence": "prospective", "as_of": "2027-05-03", "active_probability_model": "adaptive_v5"}
    good = review_candidates(sample, {"coverage": 0.9}, **options).set_index("model")
    assert good.loc["adaptive_v5", "decision"] == "retain_v5"
    assert good.loc["score_challenger", "decision"] == "review_candidate"
    bad = review_candidates(
        sample.assign(adaptive_v5_home_probability=0.1), {"coverage": 0.9}, **options
    ).set_index("model")
    assert bad.loc["adaptive_v5", "decision"] == "rollback_review"
    initial = review_candidates(sample.iloc[:20], {"coverage": 0.9}, **options).set_index("model")
    assert initial.loc["adaptive_v5", "decision"] == "initial_retention_review"
    inadequate = review_candidates(sample, {"coverage": 0.79}, **options).set_index("model")
    assert inadequate.loc["adaptive_v5", "decision"] == "insufficient_coverage"
    history = review_candidates(sample, {"coverage": 0.9}, **{**options, "evidence": "retrospective"})
    assert history["decision"].eq("historical_only").all()
    assert load_model_policy() == policy
