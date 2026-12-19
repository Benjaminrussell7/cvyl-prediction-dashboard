from pathlib import Path
from io import StringIO
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modeling_lab"))
from recover_2026_archive import reconcile, EVIDENCE, HISTORY
from run_cold_start_experiment import load_previous_games
from cvyl_scraper.data_quality import validate_canonical_games


def test_recovered_archive_matches_source_evidence_and_preserves_snapshot():
    obs = pd.read_csv(EVIDENCE / "source_observations.csv")
    pages = pd.read_csv(EVIDENCE / "source_pages.csv")
    original = pd.read_csv(HISTORY / "cvyl_completed_games_2026_snapshot.csv")
    regular, postseason, audit = reconcile(obs, pages, original)
    assert len(pages) == 47
    assert len(original) == 156
    assert len(regular) == 221
    assert len(postseason) == 12
    assert len(set(original.game_id) & set(regular.game_id)) == 151
    assert set(regular.game_id).isdisjoint(postseason.game_id)
    assert regular.game_date.astype(str).max() == "2026-05-31"
    assert postseason.game_date.astype(str).min() == "2026-06-01"
    assert audit["archived_rows"].sum() == len(original)
    for games, stage in [(regular, "regular_season"), (postseason, "postseason_window")]:
        validate_canonical_games(games)
        saved = pd.read_csv(HISTORY / f"cvyl_completed_games_2026_recovered_{stage}.csv")
        pd.testing.assert_frame_equal(pd.read_csv(StringIO(games.to_csv(index=False))), saved)


def test_corrected_score_and_playoff_rematch_are_separate():
    reg = pd.read_csv(HISTORY / "cvyl_completed_games_2026_recovered_regular_season.csv")
    post = pd.read_csv(HISTORY / "cvyl_completed_games_2026_recovered_postseason_window.csv")
    first = reg[(reg.home_team == "RHAM 12U") & (reg.away_team == "West Hartford 12U Green")]
    rematch = post[(post.home_team == "RHAM 12U") & (post.away_team == "West Hartford 12U Green")]
    assert first[["home_score", "away_score"]].values.tolist() == [[7, 4]]
    assert rematch[["home_score", "away_score"]].values.tolist() == [[6, 3]]
    corrected = reg[(reg.game_date == "2026-05-05") & (reg.home_team == "West Hartford 12U White")]
    assert corrected[["home_score", "away_score"]].values.tolist() == [[4, 7]]
    assert not reg[(reg.game_date == "2026-04-15") & (reg.home_team.str.contains("Granby|Somers")) &
                   (reg.away_team.str.contains("Granby|Somers"))].shape[0]


def test_2027_research_prior_prefers_recovered_regular_season_archive():
    original = pd.read_csv(HISTORY / "cvyl_completed_games_2026_snapshot.csv")
    prior, source = load_previous_games(original, 2027, None)
    assert len(prior) == 221
    assert prior.game_date.max() == "2026-05-31"
    assert source.endswith("recovered_regular_season.csv")
    explicit, _ = load_previous_games(original, 2027, HISTORY / "cvyl_completed_games_2026_snapshot.csv")
    assert len(explicit) == 156


def test_quarantined_production_snapshot_is_fully_traced():
    from reconcile_production_snapshot import (
        SNAPSHOT, OUTPUT, read_rows, reconcile_production_rows,
    )

    raw = read_rows(SNAPSHOT)
    trace = reconcile_production_rows()
    assert len(raw) == len(trace) == 483
    assert sum(row["status"] == "completed" for row in raw) == 461
    assert trace == read_rows(OUTPUT)
    assert len({row["production_game_id"] for row in trace}) == 483
    accepted = {row["recovered_game_id"] for row in trace if row["disposition"] == "accepted"}
    regular = pd.read_csv(HISTORY / "cvyl_completed_games_2026_recovered_regular_season.csv")
    postseason = pd.read_csv(HISTORY / "cvyl_completed_games_2026_recovered_postseason_window.csv")
    assert len(accepted.intersection(regular.game_id)) == 220
    assert set(postseason.game_id).issubset(accepted)
    # The production snapshot is retained for audit, never for predictions.
    from cvyl_scraper.data_quality import DataQualityError
    import pytest
    with pytest.raises(DataQualityError, match="page labels were parsed as team names"):
        validate_canonical_games(pd.read_csv(SNAPSHOT))
