from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvyl_scraper.data_quality import validate_canonical_games
from cvyl_scraper.power_v5_challenger import run_experiment, run_frozen_shadow
from cvyl_scraper.seasons import select_modeling_season


DEFAULT_GAMES_CSV = ROOT / "data" / "processed" / "cvyl_games.csv"
OUTPUT_DIR = ROOT / "modeling_lab" / "outputs"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Power v5 against Power v4 without production changes."
    )
    parser.add_argument("--games", type=Path, default=DEFAULT_GAMES_CSV)
    parser.add_argument("--season", type=int)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--shadow",
        action="store_true",
        help="Evaluate the frozen v5 candidate without fitting calibration parameters.",
    )
    args = parser.parse_args()
    games = pd.read_csv(args.games)
    validate_canonical_games(games)
    games, _ = select_modeling_season(games, args.season)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.shadow:
        predictions, summary = run_frozen_shadow(games)
        predictions.to_csv(args.output_dir / "power_v5_shadow_predictions.csv", index=False)
        summary.to_csv(args.output_dir / "power_v5_shadow_summary.csv", index=False)
        print(summary.to_string(index=False))
        return

    predictions, summary, report = run_experiment(games)
    predictions.to_csv(args.output_dir / "power_v5_challenger_predictions.csv", index=False)
    summary.to_csv(args.output_dir / "power_v5_challenger_summary.csv", index=False)
    (args.output_dir / "power_v5_challenger_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
