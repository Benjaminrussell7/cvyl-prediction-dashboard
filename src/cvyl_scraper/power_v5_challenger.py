from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from cvyl_scraper.model_comparison import _completed_games, _home_result
from cvyl_scraper.model_comparison_v3 import _team_game_rows
from cvyl_scraper.power_v4_opponent_adjusted import build_power_ratings_v4_opponent_adjusted
from cvyl_scraper.probability_calibration import calibrated_power_v4_probability


DEVELOPMENT_FRACTION = 2 / 3
CHAMPION = "power_v4"
CHAMPION_SCALE = 3.0
CHAMPION_CAP = 0.85
MARGIN_MULTIPLIERS = (1.0, 1.25, 1.5)
SHADOW_MARGIN_MULTIPLIER = 1.5


@dataclass(frozen=True)
class ProbabilityCandidate:
    name: str
    scale: float
    max_probability: float = CHAMPION_CAP
    minimum_prior_games: int = 0


# Fixed before evaluating the later games. The age-aware candidates retain
# the champion conversion until both teams have three completed prior games.
PROBABILITY_CANDIDATES = (
    ProbabilityCandidate(CHAMPION, CHAMPION_SCALE),
    ProbabilityCandidate("static_scale_2_5", 2.5),
    ProbabilityCandidate("static_scale_2_0", 2.0),
    ProbabilityCandidate("static_scale_2_0_cap_90", 2.0, 0.90),
    ProbabilityCandidate("age_aware_scale_2_5", 2.5, minimum_prior_games=3),
    ProbabilityCandidate("age_aware_scale_2_0", 2.0, minimum_prior_games=3),
)

# Frozen after the 2026 chronological experiment. Shadow evaluation must not
# reselect these parameters on new-season outcomes.
SHADOW_CANDIDATE = ProbabilityCandidate("power_v5_shadow", 2.0, 0.90)

PREGAME_COLUMNS = [
    "game_id",
    "game_date",
    "home_team",
    "away_team",
    "home_prior_games",
    "away_prior_games",
    "min_prior_games",
    "home_power_v4_rating",
    "away_power_v4_rating",
    "rating_difference",
    "actual_home_result",
    "actual_margin",
]


def build_pregame_rows(games: pd.DataFrame) -> pd.DataFrame:
    """Rebuild Power v4 ratings once per date, using strictly earlier games."""
    if "season" in games.columns and games["season"].nunique() > 1:
        raise ValueError("Power v5 challenger requires one season at a time.")
    completed = _completed_games(games)
    if completed.empty:
        return pd.DataFrame(columns=PREGAME_COLUMNS)
    prior_team_games: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []

    for game_date, daily_games in completed.groupby("game_date", sort=True):
        ratings = build_power_ratings_v4_opponent_adjusted(pd.DataFrame(prior_team_games))
        rating_lookup = ratings.set_index("team").to_dict("index")

        for _, game in daily_games.iterrows():
            home = str(game["home_team"])
            away = str(game["away_team"])
            home_rating = rating_lookup.get(home, {})
            away_rating = rating_lookup.get(away, {})
            home_count = int(home_rating.get("games_played", 0))
            away_count = int(away_rating.get("games_played", 0))
            home_power = float(home_rating.get("power_rating_v4", 0.0))
            away_power = float(away_rating.get("power_rating_v4", 0.0))
            home_score = int(game["home_score"])
            away_score = int(game["away_score"])
            rows.append(
                {
                    "game_id": game["game_id"],
                    "game_date": game_date,
                    "home_team": home,
                    "away_team": away,
                    "home_prior_games": home_count,
                    "away_prior_games": away_count,
                    "min_prior_games": min(home_count, away_count),
                    "home_power_v4_rating": home_power,
                    "away_power_v4_rating": away_power,
                    "rating_difference": home_power - away_power,
                    "actual_home_result": _home_result(home_score, away_score),
                    "actual_margin": home_score - away_score,
                }
            )

        # No result from this date can enter another prediction on this date.
        for _, game in daily_games.iterrows():
            prior_team_games.extend(_team_game_rows(game))

    return pd.DataFrame(rows, columns=PREGAME_COLUMNS)


def split_chronologically(
    pregame: pd.DataFrame,
    development_fraction: float = DEVELOPMENT_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by whole dates, never by individual games within a date."""
    if not 0 < development_fraction < 1:
        raise ValueError("development_fraction must be between zero and one.")
    counts = pregame.groupby("game_date", sort=True).size()
    if len(counts) < 2:
        raise ValueError("At least two completed game dates are required.")
    target = len(pregame) * development_fraction
    cutoff = (counts.cumsum().iloc[:-1] - target).abs().idxmin()
    development = pregame[pregame["game_date"].le(cutoff)].copy()
    holdout = pregame[pregame["game_date"].gt(cutoff)].copy()
    return development, holdout


def candidate_probability(
    rating_difference: float,
    min_prior_games: int,
    candidate: ProbabilityCandidate,
) -> float:
    if min_prior_games < candidate.minimum_prior_games:
        return calibrated_power_v4_probability(rating_difference)
    return calibrated_power_v4_probability(
        rating_difference,
        scale=candidate.scale,
        min_probability=1.0 - candidate.max_probability,
        max_probability=candidate.max_probability,
    )


def adaptive_v5_probability(rating_difference: float, min_prior_games: int) -> float:
    """Frozen adaptive V5: cautious V4 for unseen opponents, V5 otherwise."""
    if min_prior_games <= 0:
        return 0.5 + (calibrated_power_v4_probability(rating_difference) - 0.5) * 0.5
    return candidate_probability(rating_difference, min_prior_games, SHADOW_CANDIDATE)


def score_candidate(frame: pd.DataFrame, candidate: ProbabilityCandidate) -> dict[str, object]:
    probabilities = _candidate_probabilities(frame, candidate)
    outcomes = frame["actual_home_result"].astype(float)
    non_ties = outcomes.ne(0.5)
    home_favorite = probabilities.ge(0.5)
    correct = home_favorite.eq(outcomes.eq(1.0))
    favorite_probabilities = probabilities.where(home_favorite, 1.0 - probabilities)
    favorite_results = outcomes.where(home_favorite, 1.0 - outcomes)
    clipped = probabilities.clip(1e-6, 1.0 - 1e-6)

    return {
        "candidate": candidate.name,
        "games": len(frame),
        "ties": int((~non_ties).sum()),
        "winner_accuracy": float(correct[non_ties].mean()) if non_ties.any() else math.nan,
        "brier_score": float(((probabilities - outcomes) ** 2).mean()),
        "log_loss": float(
            -(
                outcomes * clipped.map(math.log)
                + (1.0 - outcomes) * (1.0 - clipped).map(math.log)
            ).mean()
        ),
        "mean_favorite_probability": float(favorite_probabilities.mean()),
        "favorite_result_rate": float(favorite_results.mean()),
        "calibration_gap": float((favorite_results - favorite_probabilities).mean()),
    }


def _candidate_probabilities(frame: pd.DataFrame, candidate: ProbabilityCandidate) -> pd.Series:
    return pd.Series(
        [
            candidate_probability(float(row.rating_difference), int(row.min_prior_games), candidate)
            for row in frame.itertuples(index=False)
        ],
        index=frame.index,
        dtype=float,
    )


def select_candidate(development: pd.DataFrame) -> ProbabilityCandidate:
    """Choose on development data only; require both probability metrics to improve."""
    baseline = score_candidate(development, PROBABILITY_CANDIDATES[0])
    qualified: list[tuple[ProbabilityCandidate, dict[str, object]]] = []
    for candidate in PROBABILITY_CANDIDATES[1:]:
        metrics = score_candidate(development, candidate)
        if (
            metrics["brier_score"] < baseline["brier_score"]
            and metrics["log_loss"] < baseline["log_loss"]
        ):
            qualified.append((candidate, metrics))
    if not qualified:
        return PROBABILITY_CANDIDATES[0]
    return min(
        qualified,
        key=lambda entry: (entry[1]["brier_score"], entry[1]["log_loss"]),
    )[0]


def margin_mae(frame: pd.DataFrame, multiplier: float) -> float:
    return float((frame["rating_difference"] * multiplier - frame["actual_margin"]).abs().mean())


def run_experiment(games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    pregame = build_pregame_rows(games)
    development, holdout = split_chronologically(pregame)
    selected = select_candidate(development)
    selected_margin_multiplier = min(
        MARGIN_MULTIPLIERS,
        key=lambda value: margin_mae(development, value),
    )

    # Evaluate all candidates on development; only the frozen selector and
    # champion on holdout, preventing later games from choosing the winner.
    rows = [
        {"window": "development", **score_candidate(development, candidate)}
        for candidate in PROBABILITY_CANDIDATES
    ]
    finalists = (PROBABILITY_CANDIDATES[0],)
    if selected.name != CHAMPION:
        finalists += (selected,)
    rows.extend(
        {"window": "holdout", **score_candidate(holdout, candidate)}
        for candidate in finalists
    )
    summary = pd.DataFrame(rows)
    prediction_rows = pregame.copy()
    prediction_rows["window"] = "holdout"
    prediction_rows.loc[development.index, "window"] = "development"
    prediction_rows["power_v4_home_probability"] = _candidate_probabilities(
        pregame, PROBABILITY_CANDIDATES[0]
    )
    prediction_rows["selected_home_probability"] = _candidate_probabilities(pregame, selected)
    prediction_rows["selected_candidate"] = selected.name
    prediction_rows["selected_margin_multiplier"] = selected_margin_multiplier
    prediction_rows["selected_margin"] = pregame["rating_difference"] * selected_margin_multiplier

    report = build_report(summary, development, holdout, selected, selected_margin_multiplier)
    return prediction_rows, summary, report


def run_frozen_shadow(games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate the frozen v5 candidate on a season without fitting any parameters."""
    pregame = build_pregame_rows(games)
    champion = PROBABILITY_CANDIDATES[0]
    predictions = pregame.copy()
    predictions["power_v4_home_probability"] = _candidate_probabilities(pregame, champion)
    predictions["power_v5_home_probability"] = _candidate_probabilities(pregame, SHADOW_CANDIDATE)
    predictions["power_v4_projected_margin"] = pregame["rating_difference"]
    predictions["power_v5_projected_margin"] = pregame["rating_difference"] * SHADOW_MARGIN_MULTIPLIER
    summary = pd.DataFrame(
        [
            {**score_candidate(pregame, champion), "margin_mae": margin_mae(pregame, 1.0)},
            {
                **score_candidate(pregame, SHADOW_CANDIDATE),
                "margin_mae": margin_mae(pregame, SHADOW_MARGIN_MULTIPLIER),
            },
        ]
    )
    return predictions, summary


def build_report(
    summary: pd.DataFrame,
    development: pd.DataFrame,
    holdout: pd.DataFrame,
    selected: ProbabilityCandidate,
    margin_multiplier: float,
) -> str:
    later = summary[summary["window"].eq("holdout")].set_index("candidate")
    champion = later.loc[CHAMPION]
    challenger = later.loc[selected.name]
    passed = (
        selected.name != CHAMPION
        and challenger["brier_score"] < champion["brier_score"]
        and challenger["log_loss"] < champion["log_loss"]
    )
    decision = (
        "passes the retrospective holdout gate; run in shadow next season"
        if passed
        else "keep Power v4; challenger did not pass the retrospective holdout gate"
    )
    lines = [
        "# Power v5 challenger: chronological validation",
        "",
        f"- Development: {len(development)} games through {development['game_date'].max():%Y-%m-%d}.",
        f"- Holdout: {len(holdout)} games from {holdout['game_date'].min():%Y-%m-%d} through {holdout['game_date'].max():%Y-%m-%d}.",
        "- Each day's ratings use only earlier dates. The calibration candidate is frozen before the holdout.",
        f"- Selected using development only: `{selected.name}`; logistic scale {selected.scale:g}, maximum probability {selected.max_probability:.0%}, minimum prior games {selected.minimum_prior_games}.",
        "- Winner accuracy excludes ties; Brier and log loss treat ties as a half-result.",
        "",
        "| Window | Model | Accuracy | Brier | Log loss | Avg. favorite probability |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.window} | {row.candidate} | {row.winner_accuracy:.1%} | "
            f"{row.brier_score:.4f} | {row.log_loss:.4f} | {row.mean_favorite_probability:.1%} |"
        )
    lines.extend(
        [
            "",
            f"- Holdout Brier change: {challenger['brier_score'] - champion['brier_score']:+.4f}.",
            f"- Holdout log-loss change: {challenger['log_loss'] - champion['log_loss']:+.4f}.",
            f"- Margin multiplier selected on development: {margin_multiplier:.2f}x; holdout MAE {margin_mae(holdout, margin_multiplier):.3f} vs {margin_mae(holdout, 1.0):.3f} goals for Power v4.",
            f"- Decision: {decision}.",
            "",
            "This is a retrospective test on one small season. Earlier analysis of that season informed the candidate hypotheses, so the holdout is not an independent season. Do not promote based on this result alone.",
        ]
    )
    return "\n".join(lines) + "\n"

