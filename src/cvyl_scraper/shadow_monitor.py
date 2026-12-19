"""Prospective forecast logging and read-only model review recommendations."""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import tempfile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from cvyl_scraper.cold_start import (
    build_cold_start_forecasts,
    build_cold_start_predictions,
    score_probabilities,
)
from cvyl_scraper.score_projection_lab import (
    BASELINE as SCORE_BASELINE,
    FROZEN_SCORE_CANDIDATE,
    build_score_forecasts,
    build_score_replay,
    score_projection_metrics,
)


POLICY_VERSION = "2027-r1"
FIRST_PROSPECTIVE_SEASON = 2027
NY = ZoneInfo("America/New_York")
PROBABILITY_MODELS = {
    "power_v4": "power_v4_serving_probability",
    "power_v4_research": "power_v4_home_probability",
    "power_v5": "power_v5_home_probability",
    "adaptive_v5": "adaptive_v5_home_probability",
    "faster_learning": "faster_home_probability",
    "weak_prior": "weak_prior_home_probability",
}
SCORE_MODELS = ("current_score", "score_challenger")
REVIEW_CANDIDATES = {
    "power_v5": ("probability", "all", 40, 2),
    "adaptive_v5": ("probability", "all", 40, 2),
    "faster_learning": ("probability", "early", 50, 3),
    "weak_prior": ("probability", "prior_active", 50, 3),
    "score_challenger": ("score", "both_observed", 40, 2),
}
INITIAL_REVIEW_GAMES = 20
REVIEW_POLICY_VERSION = "2027-review-r3"
MIN_COVERAGE = 0.80
MIN_RELATIVE_IMPROVEMENT = 0.03
KEYS = ["game_id", "game_date", "home_team", "away_team"]
FORECAST_COLUMNS = [
    *KEYS, "season", "division", "home_prior_games", "away_prior_games",
    "prior_active", "rating_difference", *PROBABILITY_MODELS.values(),
    "current_score_home", "current_score_away",
    "score_challenger_home", "score_challenger_away",
]
SNAPSHOT_COLUMNS = [*FORECAST_COLUMNS, "capture_date", "captured_at_utc", "policy_version"]
SUMMARY_COLUMNS = [
    "evidence", "period", "scope", "family", "model", "games",
    "ties", "winner_accuracy", "pick_coverage", "brier_score", "log_loss",
    "team_goals_mae", "margin_mae", "total_goals_mae", "total_goals_bias",
    "power_favorite_agreement",
]
REVIEW_COLUMNS = [
    "model", "family", "scope", "games", "weeks", "coverage",
    "matched_games_to_date", "promotion_min_games", "promotion_min_weeks",
    "primary_metric", "baseline", "challenger", "relative_improvement",
    "recent_weeks_improved", "decision", "reason",
]


def _date_strings(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, errors="raise").dt.strftime("%Y-%m-%d")


def _prepare_forecasts(
    probability: pd.DataFrame, scores: pd.DataFrame, games: pd.DataFrame,
) -> pd.DataFrame:
    if probability.empty and scores.empty:
        return pd.DataFrame(columns=FORECAST_COLUMNS)
    prob = probability.copy()
    prob["game_date"] = _date_strings(prob["game_date"])
    score = scores.copy()
    score["game_date"] = _date_strings(score["game_date"])
    prob["power_v4_serving_probability"] = prob["power_v4_home_probability"].where(
        prob["min_prior_games"].gt(0), 0.5,
    )
    # The actual dashboard uses neutral odds if either side is unrated;
    # keep the separate research v4 (missing rating = 0) for diagnostics.
    prob["prior_active"] = (
        (prob["home_previous_rating"].notna() & prob["home_prior_games"].lt(5))
        | (prob["away_previous_rating"].notna() & prob["away_prior_games"].lt(5))
    )
    joined = prob[[*KEYS, "home_prior_games", "away_prior_games", "prior_active",
                   "rating_difference", *PROBABILITY_MODELS.values()]].copy()
    for model, label in [(SCORE_BASELINE, "current_score"), (FROZEN_SCORE_CANDIDATE, "score_challenger")]:
        subset = score[score["model"].eq(model)]
        if len(subset) != len(joined):
            raise ValueError("Probability and score forecast game coverage differs.")
        subset = subset[[*KEYS, "home_prior_games", "away_prior_games",
                         "projected_home_goals", "projected_away_goals"]].rename(columns={
            "projected_home_goals": f"{label}_home",
            "projected_away_goals": f"{label}_away",
        })
        match_keys = [*KEYS, "home_prior_games", "away_prior_games"]
        joined = joined.merge(subset, on=match_keys, how="left", validate="one_to_one")
        if joined[[f"{label}_home", f"{label}_away"]].isna().any().any():
            raise ValueError("Score and probability forecasts disagree on game identity or prior counts.")
    joined = joined.merge(
        games[["game_id", "season", "division"]], on="game_id", how="left", validate="one_to_one",
    )
    return joined[FORECAST_COLUMNS]


def build_scheduled_forecasts(
    games: pd.DataFrame, previous: pd.DataFrame | None, *, as_of: str,
) -> pd.DataFrame:
    # A completed season (or a gap with no upcoming schedule) still needs
    # to score the existing ledger. Avoid running predictors on empty
    # scheduled selections, whose inferred dtypes can be strings.
    eligible = games["status"].eq("scheduled") & _date_strings(games["game_date"]).gt(as_of)
    if not eligible.any():
        return pd.DataFrame(columns=FORECAST_COLUMNS)
    probability = build_cold_start_forecasts(games, previous, as_of=as_of)
    scores = build_score_forecasts(games, as_of=as_of, models=(SCORE_BASELINE, FROZEN_SCORE_CANDIDATE))
    forecasts = _prepare_forecasts(probability, scores, games)
    # No same-day capture: we cannot prove that a scheduled game has not
    # already started. The next calendar day is the earliest eligible game.
    return forecasts[forecasts["game_date"].gt(as_of)].reset_index(drop=True)


def build_replay_forecasts(
    games: pd.DataFrame, previous: pd.DataFrame | None, *, as_of: str,
) -> pd.DataFrame:
    eligible = games.loc[
        _date_strings(games["game_date"]).lt(as_of) | games["status"].eq("scheduled")
    ].copy()
    if eligible.empty:
        return pd.DataFrame(columns=FORECAST_COLUMNS)
    probability = build_cold_start_predictions(eligible, previous)
    scores = build_score_replay(eligible, models=(SCORE_BASELINE, FROZEN_SCORE_CANDIDATE))
    return _prepare_forecasts(probability, scores, eligible)


def capture_snapshot(
    games: pd.DataFrame, previous: pd.DataFrame | None, directory: Path,
    *, captured_at: datetime,
) -> tuple[Path | None, int]:
    """Create, never overwrite, one dated forecast file for a live calendar day."""
    if captured_at.tzinfo is None:
        raise ValueError("Capture time must be timezone-aware.")
    today = captured_at.astimezone(NY).date()
    seasons = pd.to_numeric(games["season"], errors="raise").unique()
    if len(seasons) != 1 or seasons[0] != today.year or today.year < FIRST_PROSPECTIVE_SEASON:
        raise ValueError("Prospective capture requires the current live season (2027 or later).")
    day = today.isoformat()
    path = directory / f"forecasts_{day}.csv"
    if path.exists():
        # Idempotent refresh: never update same-day predictions after results arrive.
        return path, 0
    forecasts = build_scheduled_forecasts(games, previous, as_of=day)
    if forecasts.empty:
        return None, 0
    forecasts["capture_date"] = day
    forecasts["captured_at_utc"] = captured_at.astimezone(timezone.utc).isoformat()
    forecasts["policy_version"] = POLICY_VERSION
    validate_snapshots(forecasts)
    directory.mkdir(parents=True, exist_ok=True)
    # Write the full CSV first, then link it into place without replacing any
    # file from another refresh. An interrupted write cannot create a ledger.
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        forecasts.to_csv(temp_path, columns=SNAPSHOT_COLUMNS, index=False)
        try:
            os.link(temp_path, path)
        except FileExistsError:
            return path, 0
    finally:
        temp_path.unlink(missing_ok=True)
    return path, len(forecasts)


def validate_snapshots(frame: pd.DataFrame) -> None:
    if set(SNAPSHOT_COLUMNS) - set(frame.columns):
        raise ValueError("Snapshot missing required columns.")
    if frame.empty:
        return
    dates = _date_strings(frame["game_date"])
    capture = _date_strings(frame["capture_date"])
    timestamps = pd.to_datetime(frame["captured_at_utc"], utc=True, errors="raise")
    local_dates = timestamps.dt.tz_convert(NY).dt.strftime("%Y-%m-%d")
    if not capture.eq(local_dates).all() or not dates.gt(capture).all():
        raise ValueError("Snapshot timestamp must precede game date and match capture date.")
    if not frame["policy_version"].eq(POLICY_VERSION).all():
        raise ValueError("Do not mix forecast policy versions.")
    seasons = pd.to_numeric(frame["season"], errors="raise")
    if not seasons.ge(FIRST_PROSPECTIVE_SEASON).all() or not seasons.eq(pd.to_datetime(capture).dt.year).all():
        raise ValueError("Snapshot season does not match capture year.")
    if frame.duplicated(["game_id", "capture_date"]).any():
        raise ValueError("Duplicate game/date in forecast ledger.")
    if frame[[*KEYS, "season", "division"]].isna().any().any():
        raise ValueError("Snapshot missing game identity.")
    if not frame["prior_active"].isin([True, False]).all():
        raise ValueError("Invalid prior availability flag.")
    for column in ("home_prior_games", "away_prior_games"):
        values = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(values).all() or values.lt(0).any() or values.mod(1).ne(0).any():
            raise ValueError("Invalid prior-game count.")
    if not np.isfinite(pd.to_numeric(frame["rating_difference"], errors="raise")).all():
        raise ValueError("Invalid rating difference.")
    for column in PROBABILITY_MODELS.values():
        values = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(values).all() or not values.between(0, 1).all():
            raise ValueError(f"Invalid forecast probabilities: {column}")
    for column in ("current_score_home", "current_score_away", "score_challenger_home", "score_challenger_away"):
        values = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(values).all() or values.lt(0).any():
            raise ValueError(f"Invalid forecast scores: {column}")


def read_snapshots(
    directory: Path, *, expected_division: str | None = None, expected_season: int | None = None,
) -> pd.DataFrame:
    frames = []
    for path in sorted(directory.glob("forecasts_*.csv")):
        frame = pd.read_csv(path, dtype={"game_id": str})
        validate_snapshots(frame)
        if expected_division is not None and not frame["division"].eq(expected_division).all():
            raise ValueError(f"Snapshot belongs to a different age group: {path.name}")
        if expected_season is not None and not pd.to_numeric(frame["season"]).eq(expected_season).all():
            raise ValueError(f"Snapshot belongs to a different season: {path.name}")
        if not frame["capture_date"].eq(path.stem.removeprefix("forecasts_")).all():
            raise ValueError(f"Snapshot date does not match file name: {path.name}")
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=SNAPSHOT_COLUMNS)
    snapshots = pd.concat(frames, ignore_index=True)
    validate_snapshots(snapshots)
    return snapshots


def join_results(
    forecasts: pd.DataFrame, games: pd.DataFrame, *, as_of: str, prospective: bool,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Join exact game identities; never substitute a different matchup or date."""
    actual = games.loc[
        games["status"].eq("completed") & _date_strings(games["game_date"]).lt(as_of),
        [*KEYS, "season", "division", "home_score", "away_score"],
    ].copy()
    actual["game_date"] = _date_strings(actual["game_date"])
    for column in ("home_score", "away_score"):
        actual[column] = pd.to_numeric(actual[column], errors="raise")
    current = forecasts.copy()
    if prospective:
        validate_snapshots(current)
        current = current[current["capture_date"].lt(as_of)]
        current = current.sort_values(["capture_date", "captured_at_utc"], kind="mergesort")
    identity = [*KEYS, "season", "division"]
    matched = current.merge(actual, on=identity, how="inner", validate="many_to_one")
    # The latest genuinely pregame snapshot is selected only AFTER checking
    # exact identity, so a corrected schedule cannot inherit different odds.
    matched = matched.drop_duplicates("game_id", keep="last").copy()
    matched["actual_home_result"] = np.where(
        matched["home_score"].gt(matched["away_score"]), 1.0,
        np.where(matched["home_score"].lt(matched["away_score"]), 0.0, 0.5),
    )
    matched["min_prior_games"] = matched[["home_prior_games", "away_prior_games"]].min(axis=1)
    dates = pd.to_datetime(matched["game_date"])
    matched["week_start"] = (dates - pd.to_timedelta(dates.dt.dayofweek, unit="D")).dt.strftime("%Y-%m-%d")
    count = len(actual)
    matched_count = len(matched)
    coverage = {
        "completed_games": count,
        "matched_forecasts": matched_count,
        "unmatched_games": count - matched_count,
        "identity_mismatches": int(actual.loc[
            actual["game_id"].isin(current["game_id"]) & ~actual["game_id"].isin(matched["game_id"]),
            "game_id",
        ].nunique()),
        "coverage": matched_count / count if count else 0.0,
    }
    return matched, coverage


def _scope(rows: pd.DataFrame, scope: str) -> pd.DataFrame:
    n = rows["min_prior_games"]
    if scope == "all":
        return rows
    if scope == "early":
        return rows[n.lt(5)]
    if scope == "unseen":
        return rows[n.eq(0)]
    if scope == "1-2":
        return rows[n.between(1, 2)]
    if scope == "3-4":
        return rows[n.between(3, 4)]
    if scope == "5+":
        return rows[n.ge(5)]
    if scope == "prior_active":
        return rows[rows["prior_active"].eq(True)]
    if scope == "both_observed":
        return rows[n.gt(0)]
    raise ValueError(f"Unknown scope: {scope}")


def _metrics(rows: pd.DataFrame, family: str, model: str) -> dict[str, object]:
    if family == "probability":
        return score_probabilities(rows, PROBABILITY_MODELS[model])
    scoring = pd.DataFrame({
        "projected_home_goals": rows[f"{model}_home"].astype(float),
        "projected_away_goals": rows[f"{model}_away"].astype(float),
        "actual_home_goals": rows["home_score"].astype(float),
        "actual_away_goals": rows["away_score"].astype(float),
        "power_v4_rating_difference": rows["rating_difference"].where(rows["min_prior_games"].gt(0), 0.0),
    })
    scoring["projected_margin"] = scoring["projected_home_goals"] - scoring["projected_away_goals"]
    return score_projection_metrics(scoring)


def summarize_monitor(rows: pd.DataFrame, *, evidence: str) -> pd.DataFrame:
    metrics = []
    periods = [("season", rows), *list(rows.groupby("week_start", sort=True))]
    for period, group in periods:
        for family, scopes, models in [
            ("probability", ("all", "early", "unseen", "1-2", "3-4", "5+", "prior_active"), PROBABILITY_MODELS),
            ("score", ("both_observed", "all"), SCORE_MODELS),
        ]:
            for scope in scopes:
                sample = _scope(group, scope)
                if sample.empty:
                    continue
                for model in models:
                    if model == "weak_prior" and scope != "prior_active":
                        continue
                    result = _metrics(sample, family, model)
                    metrics.append({
                        "evidence": evidence, "period": period, "scope": scope,
                        "family": family, "model": model, **result,
                    })
    return pd.DataFrame(metrics, columns=SUMMARY_COLUMNS)


def review_candidates(
    rows: pd.DataFrame, coverage: dict[str, object], *, evidence: str, as_of: str,
    active_probability_model: str = "power_v4",
) -> pd.DataFrame:
    """Rule-based advisory gate, never a deployment or model-selection action.

    The frozen V4 comparison baseline and thresholds are unchanged. The
    active model only determines how its prospective review is described.
    """
    if active_probability_model not in {"power_v4", "adaptive_v5"}:
        raise ValueError("Invalid active probability model for review.")
    week = pd.Timestamp(as_of).normalize()
    current_week = (week - pd.Timedelta(days=week.dayofweek)).date().isoformat()
    settled = rows[rows["week_start"].lt(current_week)]
    output = []
    for model, (family, scope, minimum, minimum_weeks) in REVIEW_CANDIDATES.items():
        group = _scope(settled, scope)
        baseline = "power_v4" if family == "probability" else "current_score"
        primary = "brier_score" if family == "probability" else "team_goals_mae"
        count, weeks = len(group), group["week_start"].nunique()
        matched_to_date = len(_scope(rows, scope))
        old_value = new_value = improvement = np.nan
        recent_improved = 0
        safeguards = False
        if count:
            old, new = _metrics(group, family, baseline), _metrics(group, family, model)
            old_value, new_value = float(old[primary]), float(new[primary])
            if old_value > 0:
                improvement = (old_value - new_value) / old_value
            if family == "probability":
                safeguards = (
                    new["log_loss"] <= old["log_loss"] + 1e-10
                    and new["winner_accuracy"] >= old["winner_accuracy"] - 0.01
                )
            else:
                safeguards = (
                    new["margin_mae"] <= old["margin_mae"] + 1e-10
                    and new["total_goals_mae"] <= old["total_goals_mae"] + 1e-10
                    and new["power_favorite_agreement"] >= old["power_favorite_agreement"] - 0.02
                )
            for _, weekly in list(group.groupby("week_start", sort=True))[-3:]:
                if _metrics(weekly, family, model)[primary] < _metrics(weekly, family, baseline)[primary]:
                    recent_improved += 1
        if evidence != "prospective":
            decision, reason = "historical_only", "Replayed predictions are not prospective promotion evidence."
        elif int(coverage.get("identity_mismatches", 0)) > 0:
            decision, reason = "identity_review", "Resolve forecast/result identity mismatches before promotion review."
        elif float(coverage["coverage"]) < MIN_COVERAGE:
            decision, reason = "insufficient_coverage", "Less than 80% of completed games have locked forecasts."
        elif count < minimum or weeks < minimum_weeks:
            if minimum == 40 and matched_to_date >= INITIAL_REVIEW_GAMES:
                decision, reason = "initial_review", (
                    f"{matched_to_date} matched games to date (including unfinished week); "
                    f"promotion requires {minimum} matched games across {minimum_weeks} settled game weeks."
                )
            else:
                decision, reason = "collect_more", f"Requires {minimum} matched games and {minimum_weeks} settled game weeks."
        elif not (improvement >= MIN_RELATIVE_IMPROVEMENT and safeguards and recent_improved >= 2):
            decision, reason = "retain_v4", "Needs 3% primary error improvement, guardrails, and improvement in 2 of last 3 settled weeks."
        else:
            decision, reason = "review_candidate", "Meets advisory gates; human review and explicit approval required."
        if model == active_probability_model == "adaptive_v5" and evidence == "prospective":
            if decision == "initial_review":
                decision = "initial_retention_review"
                reason = reason.replace("promotion requires", "retention review requires")
            elif decision == "review_candidate":
                decision, reason = "retain_v5", "Meets advisory retention gates against the V4 safety net."
            elif decision == "retain_v4":
                decision, reason = "rollback_review", (
                    "Adaptive V5 did not meet retention gates; review V4 as a manual rollback option. "
                    + reason
                )
        output.append({
            "model": model, "family": family, "scope": scope, "games": count, "weeks": weeks,
            "coverage": coverage["coverage"], "primary_metric": primary,
            "matched_games_to_date": matched_to_date,
            "promotion_min_games": minimum, "promotion_min_weeks": minimum_weeks,
            "baseline": old_value, "challenger": new_value, "relative_improvement": improvement,
            "recent_weeks_improved": recent_improved, "decision": decision, "reason": reason,
        })
    return pd.DataFrame(output, columns=REVIEW_COLUMNS)
