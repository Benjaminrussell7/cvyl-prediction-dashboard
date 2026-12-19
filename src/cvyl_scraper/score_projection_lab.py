"""Chronological score projection experiments, separate from production."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cvyl_scraper.model_comparison import _completed_games
from cvyl_scraper.model_comparison_v3 import _team_game_rows
from cvyl_scraper.power_v4_opponent_adjusted import build_power_ratings_v4_opponent_adjusted
from cvyl_scraper.power_v5_challenger import SHADOW_MARGIN_MULTIPLIER, split_chronologically


BASELINE = "current_formula"
# Selected on the 2026 development window and checked once on later dates.
# Do not re-select on 2027 shadow results.
FROZEN_SCORE_CANDIDATE = "ridge_light_margin_current_total"
DEFAULT_LEAGUE_GOALS = 6.0  # Predeclared neutral assumption, before any season results.
PROFILE_PSEUDO_GAMES = 3.0
RIDGE_PENALTIES = (3.0, 1.5)
MODELS = (
    BASELINE,
    "league_average",
    "shrunken_average",
    "ridge_offense_defense",
    "ridge_light",
    "power_margin_shrunken_total",
    "power_margin_ridge_total",
    "blended_margin_ridge_total",
    "ridge_margin_current_total",
    "ridge_light_margin_current_total",
    "power_margin_current_total",
)
ERROR_METRICS = ("team_goals_mae", "margin_mae", "total_goals_mae")
PREDICTION_COLUMNS = [
    "game_id", "game_date", "home_team", "away_team", "home_prior_games",
    "away_prior_games", "both_teams_observed", "power_v4_rating_difference",
    "model", "projected_home_goals", "projected_away_goals", "projected_margin",
    "projected_total_goals", "actual_home_goals", "actual_away_goals",
]
SUMMARY_COLUMNS = [
    "window", "model", "scope", "games", *ERROR_METRICS,
    "total_goals_bias", "power_favorite_agreement",
]


@dataclass(frozen=True)
class ScoreProjection:
    home_goals: float
    away_goals: float

    @property
    def total(self) -> float:
        return self.home_goals + self.away_goals

    @property
    def margin(self) -> float:
        return self.home_goals - self.away_goals


def score_from_total_margin(total: float, margin: float) -> ScoreProjection:
    """Recombine independent forecasts without permitting negative goals."""
    total = max(0.0, float(total))
    margin = min(total, max(-total, float(margin)))
    return ScoreProjection((total + margin) / 2.0, (total - margin) / 2.0)


@dataclass(frozen=True)
class ScoreSnapshot:
    league_goals: float
    scoring_profiles: dict[str, tuple[int, float, float]]
    power_ratings: dict[str, float]
    ridge_profiles: dict[float, dict[str, tuple[float, float]]]

    def games_played(self, team: str) -> int:
        return self.scoring_profiles.get(team, (0, 0.0, 0.0))[0]


def build_score_snapshot(prior_team_games: pd.DataFrame) -> ScoreSnapshot:
    """Fit profiles from only the earlier completed team-game rows supplied."""
    if prior_team_games.empty:
        return ScoreSnapshot(DEFAULT_LEAGUE_GOALS, {}, {}, {p: {} for p in RIDGE_PENALTIES})
    prior = prior_team_games.loc[prior_team_games["status"].eq("completed")].copy()
    if prior.empty:
        return ScoreSnapshot(DEFAULT_LEAGUE_GOALS, {}, {}, {p: {} for p in RIDGE_PENALTIES})
    for column in ("points_for", "points_against"):
        prior[column] = pd.to_numeric(prior[column], errors="raise").astype(float)
        if not np.isfinite(prior[column]).all() or prior[column].lt(0).any():
            raise ValueError("Score profiles require finite, nonnegative completed scores.")
    prior = prior.sort_values(["game_date", "game_id", "team"], kind="mergesort")
    league = float(prior["points_for"].mean())
    grouped = prior.groupby("team", sort=True).agg(
        games=("points_for", "size"), scored=("points_for", "mean"),
        allowed=("points_against", "mean"),
    )
    profiles = {
        str(team): (int(row.games), float(row.scored), float(row.allowed))
        for team, row in grouped.iterrows()
    }
    ratings = build_power_ratings_v4_opponent_adjusted(prior)
    power = dict(zip(ratings["team"], ratings["power_rating_v4"].astype(float), strict=True))
    return ScoreSnapshot(
        league,
        profiles,
        power,
        {p: _fit_ridge(prior, league, p) for p in RIDGE_PENALTIES},
    )


def _fit_ridge(
    prior: pd.DataFrame, league: float, penalty: float,
) -> dict[str, tuple[float, float]]:
    """Score = league mean + team's attack + opponent's concession effect.

    Ridge regularization pulls both effects toward zero for small samples and
    makes the fit well-defined for disconnected league schedules.
    """
    teams = sorted(set(prior["team"]) | set(prior["opponent"]))
    index = {team: i for i, team in enumerate(teams)}
    n = len(teams)
    matrix = np.zeros((len(prior), 2 * n), dtype=float)
    positions = np.arange(len(prior))
    matrix[positions, prior["team"].map(index).to_numpy(dtype=int)] = 1.0
    matrix[positions, n + prior["opponent"].map(index).to_numpy(dtype=int)] = 1.0
    centered = prior["points_for"].to_numpy(dtype=float) - league
    coefficients = np.linalg.solve(
        matrix.T @ matrix + penalty * np.eye(2 * n), matrix.T @ centered,
    )
    return {
        team: (float(coefficients[i]), float(coefficients[n + i]))
        for team, i in index.items()
    }


def _average_projection(
    snapshot: ScoreSnapshot, home: str, away: str, pseudo_games: float,
) -> ScoreProjection:
    def profile(team: str) -> tuple[float, float]:
        n, scored, allowed = snapshot.scoring_profiles.get(
            team, (0, snapshot.league_goals, snapshot.league_goals)
        )
        if not n:
            return snapshot.league_goals, snapshot.league_goals
        return (
            (n * scored + pseudo_games * snapshot.league_goals) / (n + pseudo_games),
            (n * allowed + pseudo_games * snapshot.league_goals) / (n + pseudo_games),
        )

    home_scored, home_allowed = profile(home)
    away_scored, away_allowed = profile(away)
    return ScoreProjection((home_scored + away_allowed) / 2, (away_scored + home_allowed) / 2)


def _ridge_projection(
    snapshot: ScoreSnapshot, home: str, away: str, penalty: float,
) -> ScoreProjection:
    profiles = snapshot.ridge_profiles[penalty]
    home_attack, home_concede = profiles.get(home, (0.0, 0.0))
    away_attack, away_concede = profiles.get(away, (0.0, 0.0))
    return ScoreProjection(
        max(0.0, snapshot.league_goals + home_attack + away_concede),
        max(0.0, snapshot.league_goals + away_attack + home_concede),
    )


def project_matchup_scores(
    snapshot: ScoreSnapshot, home: str, away: str,
) -> dict[str, ScoreProjection]:
    baseline = _average_projection(snapshot, home, away, 0.0)
    shrunken = _average_projection(snapshot, home, away, PROFILE_PSEUDO_GAMES)
    ridge = _ridge_projection(snapshot, home, away, RIDGE_PENALTIES[0])
    ridge_light = _ridge_projection(snapshot, home, away, RIDGE_PENALTIES[1])
    power_margin = SHADOW_MARGIN_MULTIPLIER * (
        snapshot.power_ratings.get(home, 0.0) - snapshot.power_ratings.get(away, 0.0)
    )
    return {
        BASELINE: baseline,
        "league_average": ScoreProjection(snapshot.league_goals, snapshot.league_goals),
        "shrunken_average": shrunken,
        "ridge_offense_defense": ridge,
        "ridge_light": ridge_light,
        "power_margin_shrunken_total": score_from_total_margin(shrunken.total, power_margin),
        "power_margin_ridge_total": score_from_total_margin(ridge.total, power_margin),
        "blended_margin_ridge_total": score_from_total_margin(
            ridge.total, (ridge.margin + power_margin) / 2.0,
        ),
        # Follow-up development-only hypothesis: improve separation while
        # holding the current total constant. Chosen after seeing the
        # development metrics; no alternative holdout results were inspected.
        "ridge_margin_current_total": score_from_total_margin(baseline.total, ridge.margin),
        "ridge_light_margin_current_total": score_from_total_margin(baseline.total, ridge_light.margin),
        "power_margin_current_total": score_from_total_margin(baseline.total, power_margin),
    }


def _validate_scope(games: pd.DataFrame) -> None:
    for key in ("season", "division"):
        if key not in games.columns or games[key].isna().any() or games[key].nunique() != 1:
            raise ValueError("Score experiments require one known season and division at a time.")


def _prediction_rows(
    snapshot: ScoreSnapshot, game: pd.Series, *, models: tuple[str, ...],
) -> list[dict[str, object]]:
    home, away = str(game["home_team"]), str(game["away_team"])
    home_n, away_n = snapshot.games_played(home), snapshot.games_played(away)
    forecasts = project_matchup_scores(snapshot, home, away)
    rows = []
    for model in models:
        scores = forecasts[model]
        rows.append({
            "game_id": game["game_id"], "game_date": pd.Timestamp(game["game_date"]),
            "home_team": home, "away_team": away,
            "home_prior_games": home_n, "away_prior_games": away_n,
            "both_teams_observed": home_n > 0 and away_n > 0,
            "power_v4_rating_difference": (
                snapshot.power_ratings.get(home, 0.0) - snapshot.power_ratings.get(away, 0.0)
            ),
            "model": model,
            "projected_home_goals": scores.home_goals,
            "projected_away_goals": scores.away_goals,
            "projected_margin": scores.margin,
            "projected_total_goals": scores.total,
        })
    return rows


def build_score_replay(
    games: pd.DataFrame, *, models: tuple[str, ...] = MODELS,
) -> pd.DataFrame:
    """Replay completed games with ratings frozen for each entire game date."""
    _validate_scope(games)
    completed = _completed_games(games)
    prior: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    if not completed.empty:
        completed["game_date"] = completed["game_date"].dt.normalize()
        for _, day in completed.groupby("game_date", sort=True):
            snapshot = build_score_snapshot(pd.DataFrame(prior))
            for _, game in day.iterrows():
                for row in _prediction_rows(snapshot, game, models=models):
                    row["actual_home_goals"] = float(game["home_score"])
                    row["actual_away_goals"] = float(game["away_score"])
                    predictions.append(row)
            for _, game in day.iterrows():
                prior.extend(_team_game_rows(game))
    return pd.DataFrame(predictions, columns=PREDICTION_COLUMNS)


def build_score_forecasts(
    games: pd.DataFrame, *, as_of: str, models: tuple[str, ...] = MODELS,
) -> pd.DataFrame:
    """Score future scheduled games from an explicit, pre-date snapshot."""
    _validate_scope(games)
    cutoff = pd.Timestamp(as_of).normalize()
    if pd.isna(cutoff):
        raise ValueError("A valid as-of date is required.")
    dates = pd.to_datetime(games["game_date"], errors="raise")
    prior = _completed_games(games[dates.lt(cutoff)])
    team_rows = [
        row for _, game in prior.iterrows() for row in _team_game_rows(game)
    ]
    snapshot = build_score_snapshot(pd.DataFrame(team_rows))
    scheduled = games.loc[dates.ge(cutoff) & games["status"].eq("scheduled")]
    predictions = [
        row for _, game in scheduled.iterrows()
        for row in _prediction_rows(snapshot, game, models=models)
    ]
    output = pd.DataFrame(predictions, columns=PREDICTION_COLUMNS[:-2])
    output["as_of_date"] = cutoff.date().isoformat()
    return output


def score_projection_metrics(rows: pd.DataFrame) -> dict[str, object]:
    home_error = rows["projected_home_goals"] - rows["actual_home_goals"]
    away_error = rows["projected_away_goals"] - rows["actual_away_goals"]
    power = rows["power_v4_rating_difference"]
    has_favorite = power.abs().gt(1e-12)
    agrees = (rows["projected_margin"] * power).gt(1e-12)
    return {
        "games": len(rows),
        "team_goals_mae": float((home_error.abs() + away_error.abs()).mean() / 2),
        "margin_mae": float((home_error - away_error).abs().mean()),
        "total_goals_mae": float((home_error + away_error).abs().mean()),
        "total_goals_bias": float((home_error + away_error).mean()),
        "power_favorite_agreement": float(agrees[has_favorite].mean()),
    }


def _summarize(rows: pd.DataFrame, window: str) -> pd.DataFrame:
    metrics = []
    for name, group in rows.groupby("model", sort=False):
        for scope, sample in [
            ("all", group), ("both_observed", group[group["both_teams_observed"]]),
        ]:
            if not sample.empty:
                metrics.append({
                    "window": window, "model": name, "scope": scope,
                    **score_projection_metrics(sample),
                })
    return pd.DataFrame(metrics, columns=SUMMARY_COLUMNS)


def improves_on_baseline(candidate: pd.Series, baseline: pd.Series) -> bool:
    """Require better per-team scoring with no margin/total MAE regression."""
    return bool(
        candidate["team_goals_mae"] < baseline["team_goals_mae"]
        and all(candidate[metric] <= baseline[metric] + 1e-10 for metric in ERROR_METRICS[1:])
    )


def select_score_candidate(development_summary: pd.DataFrame) -> str:
    metrics = development_summary.loc[development_summary["scope"].eq("all")].set_index("model")
    baseline = metrics.loc[BASELINE]
    qualified = metrics.loc[
        [name for name in metrics.index if name != BASELINE and improves_on_baseline(metrics.loc[name], baseline)]
    ]
    if qualified.empty:
        return BASELINE
    return str(qualified.sort_values(list(ERROR_METRICS)).index[0])


def run_score_experiment(
    games: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Select on the first two thirds by whole dates and test on later dates."""
    replay = build_score_replay(games)
    reference = replay[replay["model"].eq(BASELINE)]
    development, holdout = split_chronologically(reference)
    development_rows = replay[replay["game_id"].isin(development["game_id"])].copy()
    development_summary = _summarize(development_rows, "development")
    selected = select_score_candidate(development_summary)
    holdout_rows = replay[
        replay["game_id"].isin(holdout["game_id"]) & replay["model"].isin([BASELINE, selected])
    ].copy()
    development_rows["window"] = "development"
    holdout_rows["window"] = "holdout"
    return (
        pd.concat([development_rows, holdout_rows], ignore_index=True),
        pd.concat([development_summary, _summarize(holdout_rows, "holdout")], ignore_index=True),
        selected,
    )


def run_score_shadow(
    games: pd.DataFrame, selected: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if selected not in MODELS:
        raise ValueError(f"Unknown score model: {selected}")
    models = (BASELINE,) if selected == BASELINE else (BASELINE, selected)
    replay = build_score_replay(games, models=models)
    return replay, _summarize(replay, "shadow")
