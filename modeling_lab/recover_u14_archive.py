"""Reconcile the saved 2026 U14 evidence without accessing live data."""
from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvyl_scraper.archive_recovery import reconcile_team_observations

HISTORY = ROOT / "data/history/u14"
EVIDENCE = HISTORY / "recovery_2026"
ALIASES = ROOT / "config/team_aliases_u14.yml"


def main():
    pages = pd.read_csv(EVIDENCE / "source_pages.csv")
    observations = pd.read_csv(EVIDENCE / "source_observations.csv")
    aliases = yaml.safe_load(ALIASES.read_text(encoding="utf-8"))["aliases"]
    regular, postseason, audit = reconcile_team_observations(
        observations, pages, season=2026, division="U14 Boys",
        postseason_start="2026-06-01", aliases=aliases,
    )
    if regular.empty:
        raise ValueError("No verified regular-season U14 results; do not publish.")
    regular.to_csv(HISTORY / "cvyl_completed_games_2026_recovered_regular_season.csv", index=False)
    postseason.to_csv(HISTORY / "cvyl_completed_games_2026_recovered_postseason_window.csv", index=False)
    audit.to_csv(EVIDENCE / "reconciliation_audit.csv", index=False)
    print(audit.groupby(["stage", "disposition", "reason"]).size().to_string())
    print(f"Regular season: {len(regular)}; postseason: {len(postseason)}")


if __name__ == "__main__":
    main()
