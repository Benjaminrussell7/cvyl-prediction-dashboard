from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvyl_scraper.backtesting import _actual_winner, _completed_games
from cvyl_scraper.hybrid import power_v2_win_probability
from cvyl_scraper.model_comparison_v3 import _team_game_rows
from cvyl_scraper.power_v4_opponent_adjusted import build_power_ratings_v4_opponent_adjusted
from cvyl_scraper.probability_calibration import calibrated_power_v4_probability


DEFAULT_GAMES_CSV = ROOT / "data" / "processed" / "cvyl_games.csv"
OUTPUT_DIR = ROOT / "modeling_lab" / "outputs"
ROLLING_WINDOW_SIZE = 25
DEFAULT_TOTAL_GOALS = 12.0

VARIANT_LABELS = {
    "power_v4": "Power v4 opponent-adjusted",
    "massey_margin": "Massey-style margin rating",
    "colley_win_loss": "Colley-style win/loss rating",
    "bradley_terry": "Bradley-Terry style win probability",
    "pagerank_network": "PageRank/network strength rating",
    "ensemble_power_massey_bt": "Simple ensemble: Power v4 + Massey + Bradley-Terry",
}

PROBABILITY_SCALES = [0.15, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    games = pd.read_csv(DEFAULT_GAMES_CSV)
    completed = _completed_games(games)
    if len(completed) != 156:
        raise ValueError(f"Expected refreshed 156-game dataset, found {len(completed)} completed games.")

    predictions = run_rolling_backtests(games)
    summary = summarize_variants(predictions)
    rankings = build_final_rankings(games)
    interpretation = build_interpretation(summary, rankings, completed_games=len(completed))

    summary.to_csv(OUTPUT_DIR / "model_bakeoff_summary.csv", index=False)
    rankings.to_csv(OUTPUT_DIR / "model_bakeoff_rankings.csv", index=False)
    (OUTPUT_DIR / "model_bakeoff_interpretation.md").write_text(
        interpretation,
        encoding="utf-8",
    )
    print(f"Wrote model bakeoff outputs to {OUTPUT_DIR}")


def run_rolling_backtests(games: pd.DataFrame) -> pd.DataFrame:
    completed = _completed_games(games)
    prior_games: list[dict[str, object]] = []
    prior_team_game_rows: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []

    for game_number, (_, game) in enumerate(completed.iterrows(), start=1):
        home_team = str(game["home_team"])
        away_team = str(game["away_team"])
        home_score = int(game["home_score"])
        away_score = int(game["away_score"])
        actual_winner = _actual_winner(home_team, away_team, home_score, away_score)
        actual_home_result = _home_result(home_score, away_score)
        actual_margin = home_score - away_score
        actual_total = home_score + away_score
        total_goals_prediction = _prior_total_goals(prior_team_game_rows)
        model_ratings = build_candidate_ratings(prior_team_game_rows)
        calibrations = {
            variant: candidate_calibration(variant, ratings, prior_games)
            for variant, ratings in model_ratings.items()
        }

        for variant, ratings in model_ratings.items():
            rating_diff = ratings.get(home_team, 0.0) - ratings.get(away_team, 0.0)
            calibration = calibrations[variant]
            predicted_margin = rating_diff * calibration["margin_multiplier"]
            home_probability = home_win_probability(variant, rating_diff, calibration)
            predicted_winner = home_team if home_probability >= 0.5 else away_team
            rows.append(
                {
                    "game_number": game_number,
                    "game_id": game["game_id"],
                    "game_date": game["game_date"].date().isoformat(),
                    "home_team": home_team,
                    "away_team": away_team,
                    "variant": variant,
                    "variant_label": VARIANT_LABELS[variant],
                    "home_rating": ratings.get(home_team, 0.0),
                    "away_rating": ratings.get(away_team, 0.0),
                    "rating_diff": rating_diff,
                    "probability_scale": calibration["probability_scale"],
                    "margin_multiplier": calibration["margin_multiplier"],
                    "home_win_probability": home_probability,
                    "predicted_winner": predicted_winner,
                    "actual_winner": actual_winner,
                    "prediction_correct": predicted_winner == actual_winner,
                    "actual_home_result": actual_home_result,
                    "predicted_margin": predicted_margin,
                    "actual_margin": actual_margin,
                    "predicted_total_goals": total_goals_prediction,
                    "actual_total_goals": actual_total,
                }
            )

        prior_games.append(game.to_dict())
        prior_team_game_rows.extend(_team_game_rows(game))

    return pd.DataFrame(rows)


def build_candidate_ratings(prior_team_game_rows: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    if not prior_team_game_rows:
        return {variant: {} for variant in VARIANT_LABELS}

    team_games = pd.DataFrame(prior_team_game_rows)
    power = build_power_ratings_v4_opponent_adjusted(team_games)
    power_ratings = dict(zip(power["team"], power["power_rating_v4"], strict=False))
    games = team_games_to_games(team_games)
    ratings = {
        "power_v4": {team: float(rating) for team, rating in power_ratings.items()},
        "massey_margin": massey_ratings(games),
        "colley_win_loss": colley_ratings(games),
        "bradley_terry": bradley_terry_ratings(games),
        "pagerank_network": pagerank_ratings(games),
    }
    ratings["ensemble_power_massey_bt"] = ensemble_ratings(
        [ratings["power_v4"], ratings["massey_margin"], ratings["bradley_terry"]]
    )
    return ratings


def team_games_to_games(team_games: pd.DataFrame) -> pd.DataFrame:
    frame = team_games.copy()
    frame = frame[frame["status"] == "completed"].copy()
    frame["points_for"] = pd.to_numeric(frame["points_for"], errors="coerce")
    frame["points_against"] = pd.to_numeric(frame["points_against"], errors="coerce")
    frame = frame.dropna(subset=["game_id", "team", "opponent", "points_for", "points_against"])
    rows = []
    seen: set[str] = set()
    for game_id, group in frame.groupby("game_id", sort=False):
        if str(game_id) in seen or len(group) < 2:
            continue
        first = group.iloc[0]
        second = group.iloc[1]
        rows.append(
            {
                "game_id": game_id,
                "home_team": str(first["team"]),
                "away_team": str(second["team"]),
                "home_score": int(first["points_for"]),
                "away_score": int(second["points_for"]),
            }
        )
        seen.add(str(game_id))
    return pd.DataFrame(rows)


def massey_ratings(games: pd.DataFrame) -> dict[str, float]:
    teams = sorted(set(games["home_team"]) | set(games["away_team"])) if not games.empty else []
    if not teams:
        return {}
    index = {team: idx for idx, team in enumerate(teams)}
    rows = []
    margins = []
    for _, game in games.iterrows():
        row = np.zeros(len(teams))
        row[index[str(game["home_team"])]] = 1.0
        row[index[str(game["away_team"])]] = -1.0
        rows.append(row)
        margins.append(float(game["home_score"] - game["away_score"]))
    rows.append(np.ones(len(teams)))
    margins.append(0.0)
    solution = np.linalg.lstsq(np.vstack(rows), np.array(margins), rcond=None)[0]
    return {team: float(solution[index[team]]) for team in teams}


def colley_ratings(games: pd.DataFrame) -> dict[str, float]:
    teams = sorted(set(games["home_team"]) | set(games["away_team"])) if not games.empty else []
    if not teams:
        return {}
    index = {team: idx for idx, team in enumerate(teams)}
    matrix = np.eye(len(teams)) * 2.0
    vector = np.ones(len(teams))
    for _, game in games.iterrows():
        home = str(game["home_team"])
        away = str(game["away_team"])
        home_idx = index[home]
        away_idx = index[away]
        matrix[home_idx, home_idx] += 1.0
        matrix[away_idx, away_idx] += 1.0
        matrix[home_idx, away_idx] -= 1.0
        matrix[away_idx, home_idx] -= 1.0
        margin = float(game["home_score"] - game["away_score"])
        if margin > 0:
            vector[home_idx] += 0.5
            vector[away_idx] -= 0.5
        elif margin < 0:
            vector[home_idx] -= 0.5
            vector[away_idx] += 0.5
    solution = np.linalg.solve(matrix, vector)
    centered = solution - solution.mean()
    return {team: float(centered[index[team]]) for team in teams}


def bradley_terry_ratings(games: pd.DataFrame) -> dict[str, float]:
    teams = sorted(set(games["home_team"]) | set(games["away_team"])) if not games.empty else []
    if not teams:
        return {}
    index = {team: idx for idx, team in enumerate(teams)}
    ratings = np.zeros(len(teams))
    learning_rate = 0.08
    ridge = 0.01
    for _ in range(300):
        gradient = np.zeros(len(teams))
        for _, game in games.iterrows():
            home = str(game["home_team"])
            away = str(game["away_team"])
            margin = float(game["home_score"] - game["away_score"])
            if margin == 0:
                continue
            winner = home if margin > 0 else away
            loser = away if margin > 0 else home
            winner_idx = index[winner]
            loser_idx = index[loser]
            diff = ratings[winner_idx] - ratings[loser_idx]
            probability = 1.0 / (1.0 + math.exp(-max(min(diff, 30.0), -30.0)))
            error = 1.0 - probability
            gradient[winner_idx] += error
            gradient[loser_idx] -= error
        gradient -= ridge * ratings
        ratings += learning_rate * gradient / max(1, len(games))
        ratings -= ratings.mean()
    return {team: float(ratings[index[team]]) for team in teams}


def pagerank_ratings(games: pd.DataFrame) -> dict[str, float]:
    teams = sorted(set(games["home_team"]) | set(games["away_team"])) if not games.empty else []
    if not teams:
        return {}
    index = {team: idx for idx, team in enumerate(teams)}
    adjacency = np.zeros((len(teams), len(teams)))
    for _, game in games.iterrows():
        home = str(game["home_team"])
        away = str(game["away_team"])
        margin = float(game["home_score"] - game["away_score"])
        if margin == 0:
            continue
        winner = home if margin > 0 else away
        loser = away if margin > 0 else home
        adjacency[index[loser], index[winner]] += min(abs(margin), 6.0)
    transition = np.zeros_like(adjacency)
    for row_idx in range(len(teams)):
        row_sum = adjacency[row_idx].sum()
        transition[row_idx] = adjacency[row_idx] / row_sum if row_sum else np.ones(len(teams)) / len(teams)
    damping = 0.85
    scores = np.ones(len(teams)) / len(teams)
    for _ in range(100):
        scores = ((1.0 - damping) / len(teams)) + damping * transition.T.dot(scores)
    centered = scores - scores.mean()
    std = centered.std()
    if std > 0:
        centered = centered / std
    return {team: float(centered[index[team]]) for team in teams}


def ensemble_ratings(rating_sets: list[dict[str, float]]) -> dict[str, float]:
    teams = sorted(set().union(*[set(ratings) for ratings in rating_sets]))
    if not teams:
        return {}
    normalized_sets = []
    for ratings in rating_sets:
        values = np.array([ratings.get(team, 0.0) for team in teams], dtype=float)
        std = values.std()
        normalized = (values - values.mean()) / std if std > 0 else values - values.mean()
        normalized_sets.append(normalized)
    ensemble = np.vstack(normalized_sets).mean(axis=0)
    return {team: float(ensemble[idx]) for idx, team in enumerate(teams)}


def candidate_calibration(
    variant: str,
    ratings: dict[str, float],
    prior_games: list[dict[str, object]],
) -> dict[str, float]:
    if variant == "power_v4":
        return {"probability_scale": 3.0, "margin_multiplier": 1.0}
    if len(prior_games) < 8:
        return {"probability_scale": 1.0, "margin_multiplier": 1.0}

    frame = pd.DataFrame(prior_games)
    diffs = []
    results = []
    margins = []
    for _, game in frame.iterrows():
        home = str(game["home_team"])
        away = str(game["away_team"])
        diff = ratings.get(home, 0.0) - ratings.get(away, 0.0)
        margin = float(game["home_score"] - game["away_score"])
        diffs.append(diff)
        results.append(1.0 if margin > 0 else 0.0)
        margins.append(margin)
    best_scale = min(
        PROBABILITY_SCALES,
        key=lambda scale: log_loss_for_scale(diffs, results, scale),
    )
    denominator = sum(diff * diff for diff in diffs)
    multiplier = 1.0 if denominator <= 0 else sum(
        diff * margin for diff, margin in zip(diffs, margins, strict=False)
    ) / denominator
    multiplier = float(max(min(multiplier, 12.0), -12.0))
    return {"probability_scale": float(best_scale), "margin_multiplier": multiplier}


def home_win_probability(variant: str, rating_diff: float, calibration: dict[str, float]) -> float:
    if variant == "power_v4":
        return calibrated_power_v4_probability(rating_diff)
    return power_v2_win_probability(rating_diff, scale=calibration["probability_scale"])


def summarize_variants(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variant, group in predictions.groupby("variant", sort=False):
        rows.append(metric_row(group, variant=variant, rolling_window=None))
    max_game = int(predictions["game_number"].max()) if not predictions.empty else 0
    for start in range(1, max_game + 1, ROLLING_WINDOW_SIZE):
        end = min(max_game, start + ROLLING_WINDOW_SIZE - 1)
        window = predictions[
            (predictions["game_number"] >= start) & (predictions["game_number"] <= end)
        ]
        for variant, group in window.groupby("variant", sort=False):
            rows.append(metric_row(group, variant=variant, rolling_window=f"{start}-{end}"))

    summary = pd.DataFrame(rows)
    output_rows = []
    for _window, group in summary.groupby("rolling_window", sort=False):
        benchmark = group[group["variant"] == "power_v4"].iloc[0]
        group = group.copy()
        for column in ["winner_accuracy", "brier_score", "log_loss", "margin_mae", "total_goals_mae"]:
            group[f"delta_{column}_vs_power_v4"] = group[column] - benchmark[column]
        group["calibration_gap"] = group["favorite_actual_win_rate"] - group["favorite_mean_probability"]
        group["deeper_work_candidate"] = group.apply(deeper_work_candidate, axis=1)
        output_rows.append(group)
    output = pd.concat(output_rows, ignore_index=True)
    output["window_sort"] = output["rolling_window"].map(lambda value: 0 if value == "all" else 1)
    output = output.sort_values(
        ["window_sort", "rolling_window", "brier_score", "log_loss", "margin_mae"],
        ignore_index=True,
    ).drop(columns=["window_sort"])
    return output


def build_final_rankings(games: pd.DataFrame) -> pd.DataFrame:
    completed = _completed_games(games)
    prior_rows: list[dict[str, object]] = []
    for _, game in completed.iterrows():
        prior_rows.extend(_team_game_rows(game))
    ratings_by_variant = build_candidate_ratings(prior_rows)
    power_rank = rank_map(ratings_by_variant["power_v4"])
    rows = []
    for variant, ratings in ratings_by_variant.items():
        ranked = sorted(ratings.items(), key=lambda item: (-item[1], item[0]))[:20]
        for rank, (team, rating) in enumerate(ranked, start=1):
            benchmark_rank = power_rank.get(team)
            rows.append(
                {
                    "variant": variant,
                    "variant_label": VARIANT_LABELS[variant],
                    "rank": rank,
                    "team": team,
                    "rating": rating,
                    "power_v4_rank": benchmark_rank,
                    "rank_delta_vs_power_v4": None if benchmark_rank is None else rank - benchmark_rank,
                }
            )
    return pd.DataFrame(rows)


def rank_map(ratings: dict[str, float]) -> dict[str, int]:
    return {
        team: rank
        for rank, (team, _rating) in enumerate(
            sorted(ratings.items(), key=lambda item: (-item[1], item[0])),
            start=1,
        )
    }


def metric_row(group: pd.DataFrame, *, variant: str, rolling_window: str | None) -> dict[str, object]:
    return {
        "variant": variant,
        "variant_label": VARIANT_LABELS[variant],
        "rolling_window": rolling_window or "all",
        "games": int(len(group)),
        "winner_accuracy": float(group["prediction_correct"].mean()),
        "brier_score": brier(group["home_win_probability"], group["actual_home_result"]),
        "log_loss": log_loss(group["home_win_probability"], group["actual_home_result"]),
        "margin_mae": float((group["predicted_margin"] - group["actual_margin"]).abs().mean()),
        "total_goals_mae": float(
            (group["predicted_total_goals"] - group["actual_total_goals"]).abs().mean()
        ),
        "favorite_mean_probability": float(
            group["home_win_probability"].map(lambda value: max(value, 1.0 - value)).mean()
        ),
        "favorite_actual_win_rate": float(group["prediction_correct"].mean()),
    }


def deeper_work_candidate(row: pd.Series) -> bool:
    if row["variant"] == "power_v4":
        return False
    return bool(
        row["delta_brier_score_vs_power_v4"] < 0
        and row["delta_log_loss_vs_power_v4"] < 0
        and row["delta_winner_accuracy_vs_power_v4"] >= -0.01
        and row["delta_margin_mae_vs_power_v4"] <= 0
    )


def build_interpretation(summary: pd.DataFrame, rankings: pd.DataFrame, *, completed_games: int) -> str:
    all_games = summary[summary["rolling_window"] == "all"].copy()
    benchmark = all_games[all_games["variant"] == "power_v4"].iloc[0]
    best = all_games.sort_values(["brier_score", "log_loss", "margin_mae"]).iloc[0]
    candidates = all_games[all_games["deeper_work_candidate"]]
    top_rows = all_games.sort_values(["brier_score", "log_loss", "margin_mae"])[
        [
            "variant_label",
            "winner_accuracy",
            "brier_score",
            "log_loss",
            "margin_mae",
            "calibration_gap",
            "deeper_work_candidate",
        ]
    ]
    ranking_notes = ranking_comparison_notes(rankings)

    if candidates.empty:
        recommendation = (
            "No challenger satisfies the acceptance rule. Power v4 remains the recommended "
            "production model."
        )
    else:
        names = ", ".join(candidates["variant_label"].tolist())
        recommendation = (
            f"The following candidate(s) deserve deeper work under the acceptance rule: {names}. "
            "Do not replace Power v4 without a larger validation pass."
        )

    return "\n".join(
        [
            "# Model Bakeoff Interpretation",
            "",
            f"Dataset: refreshed local production data with {completed_games} completed games.",
            "",
            "## Summary",
            "",
            markdown_table(top_rows),
            "",
            "## Strongest Overall Model",
            "",
            (
                f"Best by Brier/log-loss ordering: {best['variant_label']} "
                f"(Brier {best['brier_score']:.4f}, log loss {best['log_loss']:.4f}, "
                f"winner accuracy {best['winner_accuracy']:.3f})."
            ),
            (
                f"Power v4 benchmark: Brier {benchmark['brier_score']:.4f}, "
                f"log loss {benchmark['log_loss']:.4f}, margin MAE {benchmark['margin_mae']:.3f}."
            ),
            "",
            "## Ranking Comparison",
            "",
            ranking_notes,
            "",
            "## Recommendation",
            "",
            recommendation,
            "",
            "This was a lab-only research bakeoff. No production code or UI was changed.",
        ]
    )


def ranking_comparison_notes(rankings: pd.DataFrame) -> str:
    notes = []
    for variant, group in rankings[rankings["variant"] != "power_v4"].groupby("variant", sort=False):
        top_five = ", ".join(group.sort_values("rank").head(5)["team"].tolist())
        mean_abs_delta = group["rank_delta_vs_power_v4"].dropna().abs().mean()
        notes.append(
            f"- {VARIANT_LABELS[variant]} top five: {top_five}. "
            f"Mean absolute top-20 rank delta vs Power v4: {mean_abs_delta:.1f}."
        )
    return "\n".join(notes)


def markdown_table(frame: pd.DataFrame) -> str:
    display = frame.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: f"{value:.4f}")
    headers = [str(column) for column in display.columns]
    rows = [[str(value) for value in row] for row in display.to_numpy()]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _home_result(home_score: int, away_score: int) -> float:
    if home_score > away_score:
        return 1.0
    if home_score < away_score:
        return 0.0
    return 0.5


def _prior_total_goals(prior_team_game_rows: list[dict[str, object]]) -> float:
    if not prior_team_game_rows:
        return DEFAULT_TOTAL_GOALS
    frame = pd.DataFrame(prior_team_game_rows)
    frame["points_for"] = pd.to_numeric(frame["points_for"], errors="coerce")
    return float(frame["points_for"].dropna().mean() * 2.0)


def brier(probabilities: pd.Series, results: pd.Series) -> float:
    return float(((probabilities - results) ** 2).mean())


def log_loss(probabilities: pd.Series, results: pd.Series) -> float:
    clipped = probabilities.clip(1e-6, 1.0 - 1e-6)
    return float(
        -(
            results * clipped.map(math.log)
            + (1.0 - results) * (1.0 - clipped).map(math.log)
        ).mean()
    )


def log_loss_for_scale(diffs: list[float], results: list[float], scale: float) -> float:
    probabilities = pd.Series([power_v2_win_probability(diff, scale=scale) for diff in diffs])
    return log_loss(probabilities, pd.Series(results))


if __name__ == "__main__":
    main()
