from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvyl_scraper.data_quality import validate_canonical_games
from cvyl_scraper.score_projection_lab import (
    BASELINE,
    ERROR_METRICS,
    FROZEN_SCORE_CANDIDATE,
    build_score_forecasts,
    improves_on_baseline,
    run_score_experiment,
    run_score_shadow,
)
from cvyl_scraper.seasons import select_modeling_season

DEFAULT_GAMES_CSV = ROOT / "data" / "processed" / "cvyl_games.csv"
OUTPUT_DIR = ROOT / "modeling_lab" / "outputs"


def build_report(
    season: int, predictions: pd.DataFrame, summary: pd.DataFrame, selected: str, *, shadow: bool,
) -> str:
    baseline_rows = predictions[predictions["model"].eq(BASELINE)]
    lines = [
        f"# {season} score projection {'shadow' if shadow else 'experiment'}",
        "",
        f"- Completed games: {len(baseline_rows)}; both teams previously observed: "
        f"{int(baseline_rows['both_teams_observed'].sum())}.",
        f"- {'Frozen shadow' if shadow else 'Development-selected'} candidate: `{selected}`.",
        "- Ratings and scoring profiles are frozen before each whole game date.",
        "- The current-formula benchmark exactly matches production scoring for observed teams. "
        "For unobserved teams, this lab uses the prior league mean (six goals per team before "
        "any completed games), rather than excluding matchups where production cannot return scores.",
        "- All projections are nonnegative, and projected margin and total are derived from the same pair of scores.",
    ]
    if not shadow and not predictions.empty:
        for window, group in baseline_rows.groupby("window", sort=False):
            lines.append(
                f"- {window.title()}: {len(group)} games, "
                f"{group['game_date'].min():%Y-%m-%d} through {group['game_date'].max():%Y-%m-%d}."
            )
    lines.extend([
        "",
        "| Window | Model | Scope | Games | Team goals MAE | Margin MAE | Total MAE | Total bias | V4 favorite agreement |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.window} | {row.model} | {row.scope} | {row.games} | "
            f"{row.team_goals_mae:.3f} | {row.margin_mae:.3f} | {row.total_goals_mae:.3f} | "
            f"{row.total_goals_bias:+.3f} | {row.power_favorite_agreement:.1%} |"
        )
    window = "shadow" if shadow else "holdout"
    lines.extend(["", "## Decision", ""])
    if not summary.empty and selected != BASELINE:
        compare = summary[
            summary["window"].eq(window) & summary["scope"].eq("all")
        ].set_index("model")
        old, new = compare.loc[BASELINE], compare.loc[selected]
        for metric in ERROR_METRICS:
            lines.append(f"- {metric}: {old[metric]:.3f} → {new[metric]:.3f} "
                         f"({new[metric] - old[metric]:+.3f} goals).")
        lines.append(
            "- Passes retrospective error gate; " if improves_on_baseline(new, old)
            else "- Does not pass the error gate; "
        )
        lines[-1] += "continue research in shadow; no production promotion."
    elif summary.empty:
        lines.append("No completed games are available to score yet.")
    else:
        lines.append("No challenger met the development gate. Retain the current formula.")
    lines.extend([
        "",
        "## Method and limitations",
        "",
        "- Opponent-adjusted scoring fits regularized attack and concession coefficients from completed earlier results.",
        "- The lighter ridge model uses penalty 1.5; the standard candidate uses 3.0. "
        "A separate power-margin score rule uses the previously frozen 1.5× V4 margin scale.",
        "- After inspecting the initial development errors, three additional candidates retained the current "
        "total-goals formula while replacing the projected margin. The baseline's holdout metrics were "
        "already visible, but no alternative holdout results were examined before this follow-up selection.",
        "- Selection minimizes development per-team goals MAE, with no regression in margin or total MAE.",
        "- A score model can disagree with Power V4's favorite. The agreement column reports this separately; "
        "the research score model never replaces calibrated win probabilities.",
        "- This dataset is a partial single season, not independent prospective validation. "
        "The 2027 shadow comparison freezes the selected candidate and never fits new selection rules to 2027 outcomes.",
        "- No production model, data pipeline, or Streamlit page is modified by this experiment.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare projected scores without changing production.")
    parser.add_argument("--games", type=Path, default=DEFAULT_GAMES_CSV)
    parser.add_argument("--season", type=int)
    parser.add_argument("--shadow", action="store_true", help="Replay the frozen 2026 score challenger.")
    parser.add_argument("--as-of", help="Optional YYYY-MM-DD cutoff for scheduled-game forecasts.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    all_games = pd.read_csv(args.games)
    validate_canonical_games(all_games)
    games, season = select_modeling_season(all_games, args.season)
    if args.shadow:
        selected = FROZEN_SCORE_CANDIDATE
        predictions, summary = run_score_shadow(games, selected)
    else:
        predictions, summary, selected = run_score_experiment(games)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"score_projection_{season}" + ("_shadow" if args.shadow else "")
    predictions.to_csv(args.output_dir / f"{stem}_predictions.csv", index=False)
    summary.to_csv(args.output_dir / f"{stem}_summary.csv", index=False)
    report = build_report(season, predictions, summary, selected, shadow=args.shadow)
    (args.output_dir / f"{stem}_report.md").write_text(report, encoding="utf-8")
    print(report)
    if args.as_of:
        models = (BASELINE,) if selected == BASELINE else (BASELINE, selected)
        forecasts = build_score_forecasts(games, as_of=args.as_of, models=models)
        date = pd.Timestamp(args.as_of).date().isoformat()
        forecasts.to_csv(args.output_dir / f"{stem}_forecasts_{date}.csv", index=False)
        print(f"Wrote {forecasts['game_id'].nunique()} scheduled-game forecasts as of {date}.")


if __name__ == "__main__":
    main()
