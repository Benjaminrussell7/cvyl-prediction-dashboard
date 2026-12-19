"""Research-only, whole-date replay of fixed early-season prediction rules."""
from __future__ import annotations

import math

import pandas as pd

from cvyl_scraper.model_reliability import prior_games_bucket
from cvyl_scraper.modeling import build_team_games
from cvyl_scraper.power_v2 import DEFAULT_SHRINKAGE_FACTOR
from cvyl_scraper.power_v4_opponent_adjusted import build_power_ratings_v4_opponent_adjusted
from cvyl_scraper.power_v5_challenger import (
    SHADOW_CANDIDATE,
    adaptive_v5_probability,
    build_pregame_rows,
    candidate_probability,
)
from cvyl_scraper.probability_calibration import calibrated_power_v4_probability
from cvyl_scraper.seasons import select_modeling_season
from cvyl_scraper.team_matching import normalize_team_key


EARLY_GAMES = 5
PRIOR_RETENTION = 0.20
PRIOR_CAP = 1.0
PRIOR_MIN_COMPLETED_GAMES = 3
FAST_SHRINKAGE_FACTOR = 2.5
MODEL_COLUMNS = {
    "neutral": "neutral_home_probability",
    "power_v4": "power_v4_home_probability",
    "power_v5_shadow": "power_v5_home_probability",
    "cautious_start": "cautious_home_probability",
    "faster_learning": "faster_home_probability",
    "adaptive_v5": "adaptive_v5_home_probability",
    "weak_prior": "weak_prior_home_probability",
}


def early_weight(games_played: int) -> float:
    """Linearly retire the cold-start adjustment after five completed games."""
    if games_played < 0:
        raise ValueError("Games played must not be negative.")
    return max(0.0, 1.0 - games_played / EARLY_GAMES)


def weak_prior_adjustment(previous_rating: float, games_played: int) -> float:
    # Same team name is not proof of roster continuity. Keep the contribution
    # small even on opening day and remove it as current-season evidence arrives.
    capped = max(-PRIOR_CAP, min(PRIOR_CAP, previous_rating * PRIOR_RETENTION))
    return capped * early_weight(games_played)


def faster_rating(rating: float, games_played: int) -> float:
    """Undo part of v4's final shrinkage for sparse *current-season* evidence."""
    if not games_played:
        return 0.0
    ratio = (games_played + DEFAULT_SHRINKAGE_FACTOR) / (
        games_played + FAST_SHRINKAGE_FACTOR
    )
    return rating * (1.0 + (ratio - 1.0) * early_weight(games_played))


def _single_division(games: pd.DataFrame) -> str:
    if "division" not in games or games["division"].isna().any():
        raise ValueError("Cold-start evaluation requires a known division.")
    divisions = games["division"].astype(str).str.strip().unique()
    if len(divisions) != 1 or not divisions[0]:
        raise ValueError("Cold-start evaluation requires exactly one division.")
    return str(divisions[0])


def build_previous_season_ratings(
    target_games: pd.DataFrame, previous_games: pd.DataFrame | None
) -> dict[str, float]:
    """Only exact normalized team names in the immediately preceding season qualify.

    Previous-season games must occur before the first target-season game date.
    Teams with fewer than three completed prior-season games receive no prior.
    No matching across age divisions, club-name guesses, or future seasons.
    """
    target, season = select_modeling_season(target_games)
    if len(target) != len(target_games):
        raise ValueError("Target games must contain one season only.")
    division = _single_division(target)
    if previous_games is None or previous_games.empty:
        return {}
    prior = previous_games.loc[
        pd.to_numeric(previous_games["season"], errors="coerce").eq(season - 1)
        & previous_games["division"].astype(str).str.strip().eq(division)
        & previous_games["status"].eq("completed")
    ].copy()
    if prior.empty:
        return {}
    dates = pd.to_datetime(prior["game_date"], errors="coerce")
    target_dates = pd.to_datetime(target["game_date"], errors="coerce")
    if dates.isna().any() or target_dates.isna().any() or dates.ge(target_dates.min()).any():
        raise ValueError("Previous-season results must be dated strictly before the target season.")
    if prior["game_id"].duplicated().any():
        raise ValueError("Previous-season games must have unique game IDs.")
    ratings = build_power_ratings_v4_opponent_adjusted(build_team_games(prior))
    ratings = ratings[ratings["games_played"].ge(PRIOR_MIN_COMPLETED_GAMES)]
    keys = ratings["team"].map(normalize_team_key)
    if keys.duplicated().any():
        raise ValueError("Previous-season team names are ambiguous after normalization.")
    return dict(zip(keys, ratings["power_rating_v4"].astype(float), strict=True))


def build_cold_start_predictions(
    target_games: pd.DataFrame,
    previous_games: pd.DataFrame | None = None,
) -> pd.DataFrame:
    previous = build_previous_season_ratings(target_games, previous_games)
    return _apply_cold_start_rules(build_pregame_rows(target_games), previous)


def build_cold_start_forecasts(
    target_games: pd.DataFrame,
    previous_games: pd.DataFrame | None = None,
    *,
    as_of: str,
) -> pd.DataFrame:
    """Forecast upcoming scheduled games from one explicitly dated rating snapshot.

    No results from the cutoff date or beyond are available, even if the input
    contains a retrospective season. All upcoming games share the same snapshot.
    """
    previous = build_previous_season_ratings(target_games, previous_games)
    cutoff = pd.Timestamp(as_of).normalize()
    if pd.isna(cutoff):
        raise ValueError("A valid as-of date is required.")
    dates = pd.to_datetime(target_games["game_date"], errors="raise")
    prior = target_games[target_games["status"].eq("completed") & dates.lt(cutoff)]
    ratings = build_power_ratings_v4_opponent_adjusted(build_team_games(prior))
    lookup = ratings.set_index("team").to_dict("index")
    rows = target_games.loc[
        target_games["status"].eq("scheduled") & dates.ge(cutoff),
        ["game_id", "game_date", "home_team", "away_team"],
    ].copy()
    rows["as_of_date"] = cutoff.date().isoformat()
    for side in ("home", "away"):
        rows[f"{side}_prior_games"] = rows[f"{side}_team"].map(
            lambda team: int(lookup.get(team, {}).get("games_played", 0))
        )
        rows[f"{side}_power_v4_rating"] = rows[f"{side}_team"].map(
            lambda team: float(lookup.get(team, {}).get("power_rating_v4", 0.0))
        )
    rows["min_prior_games"] = rows[["home_prior_games", "away_prior_games"]].min(axis=1)
    rows["rating_difference"] = rows["home_power_v4_rating"] - rows["away_power_v4_rating"]
    return _apply_cold_start_rules(rows, previous)


def _apply_cold_start_rules(rows: pd.DataFrame, previous: dict[str, float]) -> pd.DataFrame:
    rows = rows.copy()
    rows["prior_games_bucket"] = rows["min_prior_games"].map(prior_games_bucket)
    rows["home_previous_rating"] = rows["home_team"].map(
        lambda team: previous.get(normalize_team_key(team))
    )
    rows["away_previous_rating"] = rows["away_team"].map(
        lambda team: previous.get(normalize_team_key(team))
    )
    rows["home_prior_adjustment"] = [
        weak_prior_adjustment(float(prior), int(n)) if pd.notna(prior) else 0.0
        for prior, n in zip(rows["home_previous_rating"], rows["home_prior_games"], strict=True)
    ]
    rows["away_prior_adjustment"] = [
        weak_prior_adjustment(float(prior), int(n)) if pd.notna(prior) else 0.0
        for prior, n in zip(rows["away_previous_rating"], rows["away_prior_games"], strict=True)
    ]
    rows["neutral_home_probability"] = 0.5
    rows["power_v4_home_probability"] = rows["rating_difference"].map(calibrated_power_v4_probability)
    rows["power_v5_home_probability"] = [
        candidate_probability(float(diff), int(n), SHADOW_CANDIDATE)
        for diff, n in zip(rows["rating_difference"], rows["min_prior_games"], strict=True)
    ]
    rows["cautious_home_probability"] = [
        0.5 + (float(p) - 0.5) * (1.0 - 0.5 * early_weight(int(n)))
        for p, n in zip(rows["power_v4_home_probability"], rows["min_prior_games"], strict=True)
    ]
    rows["faster_home_probability"] = [
        calibrated_power_v4_probability(
            faster_rating(float(rating_a), int(n_a)) - faster_rating(float(rating_b), int(n_b))
        )
        for rating_a, rating_b, n_a, n_b in zip(
            rows["home_power_v4_rating"], rows["away_power_v4_rating"],
            rows["home_prior_games"], rows["away_prior_games"], strict=True,
        )
    ]
    # Proposed after inspecting the 2026 opening-game buckets. This is not an
    # independently validated improvement; freeze it before the 2027 season.
    rows["adaptive_v5_home_probability"] = [
        adaptive_v5_probability(float(diff), int(n))
        for diff, n in zip(rows["rating_difference"], rows["min_prior_games"], strict=True)
    ]
    rows["weak_prior_home_probability"] = [
        calibrated_power_v4_probability(float(diff) + float(a) - float(b))
        for diff, a, b in zip(
            rows["rating_difference"], rows["home_prior_adjustment"],
            rows["away_prior_adjustment"], strict=True,
        )
    ]
    return rows


def _buckets(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    both_unseen = rows["home_prior_games"].eq(0) & rows["away_prior_games"].eq(0)
    return {
        "all games": rows,
        "first 5 games (either team)": rows[rows["min_prior_games"].lt(EARLY_GAMES)],
        "both teams unseen": rows[both_unseen],
        "one team unseen": rows[rows["min_prior_games"].eq(0) & ~both_unseen],
        "1-2 prior games": rows[rows["min_prior_games"].between(1, 2)],
        "3-4 prior games": rows[rows["min_prior_games"].between(3, 4)],
        "5+ prior games": rows[rows["min_prior_games"].ge(EARLY_GAMES)],
    }


def score_probabilities(frame: pd.DataFrame, column: str) -> dict[str, object]:
    probability = frame[column].astype(float)
    outcome = frame["actual_home_result"].astype(float)
    non_ties = outcome.ne(0.5)
    neutral = probability.sub(0.5).abs().lt(1e-12)
    correct = probability.gt(0.5).eq(outcome.eq(1.0)).astype(float)
    correct = correct.where(~neutral, 0.5)
    clipped = probability.clip(1e-6, 1.0 - 1e-6)
    return {
        "games": len(frame),
        "ties": int((~non_ties).sum()),
        # A genuinely neutral prediction receives 50% expected pick credit,
        # rather than assigning the home team as an arbitrary favorite.
        "winner_accuracy": float(correct[non_ties].mean()),
        "pick_coverage": float((~neutral[non_ties]).mean()),
        "brier_score": float(((probability - outcome) ** 2).mean()),
        "log_loss": float(
            -(outcome * clipped.map(math.log) + (1.0 - outcome) * (1.0 - clipped).map(math.log)).mean()
        ),
    }


def summarize_cold_start(predictions: pd.DataFrame) -> pd.DataFrame:
    prior_available = bool(
        predictions["home_previous_rating"].notna().any()
        or predictions["away_previous_rating"].notna().any()
    )
    results = []
    for label, bucket in _buckets(predictions).items():
        if bucket.empty:
            continue
        for model, column in MODEL_COLUMNS.items():
            if model == "weak_prior" and not prior_available:
                # No cross-season evidence is a missing experiment, not a tied score.
                continue
            results.append({"bucket": label, "model": model, **score_probabilities(bucket, column)})
    return pd.DataFrame(results, columns=[
        "bucket", "model", "games", "ties", "winner_accuracy",
        "pick_coverage", "brier_score", "log_loss",
    ])


def run_cold_start_experiment(
    target_games: pd.DataFrame, previous_games: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    predictions = build_cold_start_predictions(target_games, previous_games)
    return predictions, summarize_cold_start(predictions)
