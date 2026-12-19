"""Release guard: all serving assets must be present in a clean checkout."""
from pathlib import Path
import subprocess

import pandas as pd
import pytest

from cvyl_scraper.data_quality import validate_canonical_games
from cvyl_scraper.league_scope import AGE_GROUPS, require_age_group
from cvyl_scraper.refresh_workflow import PROCESSED_FILES, scoped
from cvyl_scraper.model_policy import load_model_policy

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("group", list(AGE_GROUPS))
def test_release_contains_complete_scoped_model_tables(group):
    directory = scoped(ROOT / "data/processed", group)
    paths = [directory / name for name in PROCESSED_FILES]
    assert all(path.is_file() for path in paths), [path for path in paths if not path.is_file()]
    games = pd.read_csv(directory / "cvyl_games.csv", dtype={"game_id": str})
    validate_canonical_games(games)
    require_age_group(games, AGE_GROUPS[group])
    assert games["season"].nunique() == 1
    completed = games["status"].eq("completed").sum()
    summary = pd.read_csv(directory / "cvyl_model_comparison_power_v4_summary.csv")
    assert summary["total_games"].iloc[0] == completed
    assert len(pd.read_csv(directory / "cvyl_model_comparison_power_v4.csv")) == completed
    assert pd.read_csv(directory / "cvyl_power_v4_reliability.csv")["games"].sum() == completed
    # In a Git checkout, even untracked release files must be eligible for
    # an ordinary git add. In an exported checkout the existence test above
    # is the release guard.
    if (ROOT / ".git").exists():
        result = subprocess.run(
            ["git", "check-ignore", "--no-index", *[str(p.relative_to(ROOT)) for p in paths]],
            cwd=ROOT, capture_output=True, text=True,
        )
        assert result.returncode == 1, f"Release tables are ignored or git errored: {result.stdout}{result.stderr}"


def test_release_policy_and_club_branding_are_present():
    policy = load_model_policy()
    assert policy.probability_model in {"power_v4", "adaptive_v5"}
    assert policy.score_model in {"current_formula", "ridge_light_margin_current_total"}
    assert (ROOT / "data/processed/cvyl_club_branding.csv").is_file()
