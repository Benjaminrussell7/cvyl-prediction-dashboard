from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvyl_scraper.cold_start import build_cold_start_forecasts, run_cold_start_experiment
from cvyl_scraper.data_quality import validate_canonical_games
from cvyl_scraper.seasons import select_modeling_season

DEFAULT_GAMES_CSV = ROOT / "data" / "processed" / "cvyl_games.csv"
HISTORY_DIR = ROOT / "data" / "history"
OUTPUT_DIR = ROOT / "modeling_lab" / "outputs"


def load_previous_games(
    all_games: pd.DataFrame, season: int, explicit_path: Path | None,
    *, age_group: str | None = None,
) -> tuple[pd.DataFrame | None, str]:
    if age_group is None:
        current = all_games.loc[pd.to_numeric(all_games["season"], errors="coerce").eq(season)]
        scope = current if not current.empty else all_games
        divisions = scope["division"].dropna().unique()
        if len(divisions) != 1:
            raise ValueError("Select exactly one age group before loading a prior.")
        age_group = str(divisions[0])
    if age_group not in ("U12 Boys", "U14 Boys"):
        raise ValueError(f"Unsupported prior age group: {age_group!r}")
    history = HISTORY_DIR if age_group == "U12 Boys" else HISTORY_DIR / "u14"

    def read_archive(path: Path, *, recovered: bool = False) -> pd.DataFrame:
        prior = pd.read_csv(path, dtype={"game_id": str})
        validate_canonical_games(prior)
        if not prior["division"].eq(age_group).all():
            raise ValueError(f"Previous-season archive must contain only {age_group}.")
        if not pd.to_numeric(prior["season"], errors="coerce").eq(season - 1).all():
            raise ValueError(f"Previous-season archive must contain only season {season - 1}.")
        if recovered and not prior["status"].eq("completed").all():
            raise ValueError("Recovered archive must contain only completed regular-season games.")
        return prior

    if explicit_path is not None:
        return read_archive(explicit_path), str(explicit_path)
    recovered = history / f"cvyl_completed_games_{season - 1}_recovered_regular_season.csv"
    if recovered.is_file():
        return read_archive(recovered, recovered=True), str(recovered.relative_to(ROOT))
    previous = all_games[
        pd.to_numeric(all_games["season"], errors="coerce").eq(season - 1)
        & all_games["division"].eq(age_group)
    ]
    if not previous.empty:
        return previous, "Previous season in input games file"
    for suffix in ("dashboard_rollover", "snapshot"):
        snapshot = history / f"cvyl_completed_games_{season - 1}_{suffix}.csv"
        if snapshot.is_file():
            return read_archive(snapshot), str(snapshot.relative_to(ROOT))
    return None, "No previous-season data available"


def build_report(
    season: int, predictions: pd.DataFrame, summary: pd.DataFrame, prior_source: str,
) -> str:
    early = predictions[predictions["min_prior_games"].lt(5)]
    both_unseen = predictions["home_prior_games"].eq(0) & predictions["away_prior_games"].eq(0)
    either_unseen = predictions["min_prior_games"].eq(0)
    prior_covered = predictions["home_previous_rating"].notna() | predictions["away_previous_rating"].notna()
    lines = [
        f"# {season} early-season cold-start experiment",
        "",
        f"- Completed games: {len(predictions)}; date range: "
        + (f"{predictions['game_date'].min():%Y-%m-%d} through {predictions['game_date'].max():%Y-%m-%d}." if not predictions.empty else "none yet."),
        f"- First five games for either team: {len(early)} matchups.",
        f"- At least one unseen team: {int(either_unseen.sum())}; both unseen: {int(both_unseen.sum())}.",
        f"- Previous-season source: {prior_source}.",
        f"- Matchups with at least one qualifying previous-season rating: {int(prior_covered.sum())}.",
        "- Whole-date replay: no target-day or later result enters current ratings.",
        "- Neutral probabilities receive half credit for expected winner accuracy; actual ties are excluded from accuracy and scored as half-results for Brier/log loss.",
        "",
        "| Bucket | Model | Games | Accuracy | Pick coverage | Brier | Log loss |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.bucket} | {row.model} | {row.games} | {row.winner_accuracy:.1%} | "
            f"{row.pick_coverage:.1%} | {row.brier_score:.4f} | {row.log_loss:.4f} |"
        )
    lines.extend([
        "",
        "## Fixed research rules",
        "",
        "- Cautious start: reduce confidence toward 50% by up to half, fading after five games.",
        "- Faster learning: temporarily reduce the final v4 shrinkage on observed team ratings, fading after five games.",
        "- Weak prior: for a matching team in the same division from the immediately previous season with at least three games, retain 20% of its v4 rating, capped at ±1 rating unit; fade the contribution to zero by five games.",
        "- Power v5 uses the already-frozen shadow calibration; it is not re-fit here.",
        "- Adaptive v5: use cautious v4 probabilities when either team is unseen, and frozen v5 once both have played. Proposed after viewing the 2026 buckets; its 2026 results are post-hoc.",
        "",
        "## Interpretation",
        "",
        "The variants are research-only and do not modify production ratings or Streamlit. "
        "The 2026 analysis is retrospective, not independent validation of a newly selected variant. "
        "Same-name teams can have entirely different youth rosters. A prior-season snapshot may also be incomplete.",
    ])
    if not prior_covered.any():
        lines.append("Cross-season carryover is not evaluated because no qualifying previous-season team data exists.")
    lines.append("Keep the alternatives frozen and compare them prospectively on new-season results before considering a promotion.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare fixed cold-start rules in the modeling lab.")
    parser.add_argument("--games", type=Path, default=DEFAULT_GAMES_CSV)
    parser.add_argument("--season", type=int)
    parser.add_argument("--prior-games", type=Path, help="Optional preceding-season canonical games CSV.")
    parser.add_argument("--as-of", help="Optional YYYY-MM-DD cutoff for upcoming schedule shadow forecasts.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    all_games = pd.read_csv(args.games)
    validate_canonical_games(all_games)
    target, season = select_modeling_season(all_games, args.season)
    previous, prior_source = load_previous_games(all_games, season, args.prior_games, age_group=str(target["division"].iloc[0]))
    predictions, summary = run_cold_start_experiment(target, previous)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"cold_start_{season}"
    predictions.to_csv(args.output_dir / f"{stem}_predictions.csv", index=False)
    summary.to_csv(args.output_dir / f"{stem}_summary.csv", index=False)
    report = build_report(season, predictions, summary, prior_source)
    (args.output_dir / f"{stem}_report.md").write_text(report, encoding="utf-8")
    if args.as_of:
        forecasts = build_cold_start_forecasts(target, previous, as_of=args.as_of)
        dated_stem = pd.Timestamp(args.as_of).date().isoformat()
        forecasts.to_csv(args.output_dir / f"{stem}_forecasts_{dated_stem}.csv", index=False)
        print(f"Wrote {len(forecasts)} scheduled-game forecasts as of {dated_stem}.")
    print(report)


if __name__ == "__main__":
    main()
