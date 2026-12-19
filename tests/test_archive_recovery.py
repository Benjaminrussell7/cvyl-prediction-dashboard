from pathlib import Path

import pandas as pd
import pytest
import yaml

from cvyl_scraper.archive_recovery import reconcile_team_observations
from cvyl_scraper.data_quality import validate_canonical_games

ROOT = Path(__file__).resolve().parents[1]


def _pages():
    return pd.DataFrame([
        {"title": team, "url": f"https://www.cvyl.org/team/{i}/games", "season": 2026}
        for i, team in enumerate(["Avon 14U", "Berlin 14U"])
    ])


def _observation(day, team, opponent, score, venue="vs.", marker="", final=True):
    source = _pages().set_index("title").loc[team, "url"]
    return dict(date=day, team=team, opponent=opponent, team_score=score[0], opponent_score=score[1],
                source_url=source, venue=venue, marker=marker, final=final)


def test_recovery_quarantines_conflicts_excludes_unverified_and_separates_postseason():
    pages = _pages()
    rows = [
        _observation("2026-04-01", "Avon 14U", "Berlin", (8, 4)),
        _observation("2026-04-01", "Berlin 14U", "Avon 14U", (4, 8), venue="@"),
        _observation("2026-04-02", "Avon 14U", "Berlin", (8, 4)),
        _observation("2026-04-02", "Berlin 14U", "Avon 14U", (3, 8), venue="@"),
        _observation("2026-04-03", "Avon 14U", "Berlin 12U", (8, 4)),
        _observation("2026-04-04", "Avon 14U", "Berlin", (None, None), final=False),
        _observation("2026-06-01", "Avon 14U", "Berlin", (9, 5), marker="Playoff"),
    ]
    reg, post, audit = reconcile_team_observations(
        pd.DataFrame(rows), pages, season=2026, division="U14 Boys",
        postseason_start="2026-06-01", aliases={"Berlin": "Berlin 14U"},
    )
    assert len(reg) == len(post) == 1
    assert reg.iloc[0]["away_team"] == "Berlin 14U"
    assert post.iloc[0]["home_score"] == 9
    assert list(audit.disposition) == ["accepted", "quarantined", "excluded", "excluded", "accepted"]
    assert reg.iloc[0]["game_id"] != post.iloc[0]["game_id"]


def test_actual_recovered_u14_archive_is_reproducible_and_isolated():
    directory = ROOT / "data/history/u14"
    evidence = directory / "recovery_2026"
    pages = pd.read_csv(evidence / "source_pages.csv")
    obs = pd.read_csv(evidence / "source_observations.csv")
    aliases = yaml.safe_load((ROOT / "config/team_aliases_u14.yml").read_text())["aliases"]
    reg, post, audit = reconcile_team_observations(
        obs, pages, season=2026, division="U14 Boys", postseason_start="2026-06-01", aliases=aliases)
    assert len(pages) == 46 and len(obs) == 485
    assert len(reg) == 207 and len(post) == 13
    for frame, suffix in [(reg, "regular_season"), (post, "postseason_window")]:
        validate_canonical_games(frame)
        assert frame["division"].eq("U14 Boys").all()
        assert frame["season"].eq(2026).all()
        saved = pd.read_csv(directory / f"cvyl_completed_games_2026_recovered_{suffix}.csv")
        assert saved["game_id"].tolist() == frame["game_id"].tolist()
        assert saved["home_score"].tolist() == frame["home_score"].tolist()
        assert saved["away_score"].tolist() == frame["away_score"].tolist()
    u12 = pd.read_csv(ROOT / "data/history/cvyl_completed_games_2026_recovered_regular_season.csv")
    assert set(reg.game_id).isdisjoint(u12.game_id)


def test_previous_games_loader_uses_u14_archive_not_u12():
    import sys
    sys.path.insert(0, str(ROOT / "modeling_lab"))
    from run_cold_start_experiment import load_previous_games
    frame = pd.read_csv(ROOT / "data/history/u14/cvyl_completed_games_2026_recovered_regular_season.csv")
    prior, source = load_previous_games(frame, 2027, None)
    assert prior["division"].eq("U14 Boys").all() and len(prior) == 207
    assert "u14/" in source
    with pytest.raises(ValueError, match="only U14 Boys"):
        load_previous_games(frame, 2027, ROOT / "data/history/cvyl_completed_games_2026_recovered_regular_season.csv")
