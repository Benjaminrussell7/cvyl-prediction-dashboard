from __future__ import annotations

from datetime import date
from pathlib import Path
import sys

import pandas as pd
import pytest
import yaml

from cvyl_scraper import cli, refresh_workflow, season_rollover as rollover
from cvyl_scraper.cleaning import build_canonical_games
from cvyl_scraper.scraping import FetchedPage


def _canonical(division="U14 Boys", season=2026):
    suffix = "14U" if division == "U14 Boys" else "12U"
    return build_canonical_games(pd.DataFrame([dict(
        game_date=f"{season}-04-01", game_time=None, season=season, division=division,
        home_team=f"Avon {suffix}", away_team=f"Granby {suffix}", home_score=8, away_score=4,
        source_name="fixture", source_url="https://www.cvyl.org/team/1/games",
    )]))


def _setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "data/processed").mkdir(parents=True)
    u12 = tmp_path / "data/processed/cvyl_games.csv"
    _canonical("U12 Boys").to_csv(u12, index=False)
    u14_source = tmp_path / "u14_input.csv"
    _canonical().to_csv(u14_source, index=False)
    config = {"sources": [
        {"name": team.lower().replace(" ", "_"), "team_name": team,
         "url": f"https://www.cvyl.org/team/{i}/games", "season": 2026, "division": "U14 Boys"}
        for i, team in enumerate(["Avon 14U", "Granby 14U"], 11)
    ]}
    (tmp_path / "config/discovered_sources_u14.yml").write_text(yaml.safe_dump(config))
    return u12, u14_source


def _run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["cli", "--age-group", "u14", *map(str, args)])
    cli.main()


def test_u14_offline_build_writes_all_outputs_and_preserves_u12(tmp_path, monkeypatch, capsys):
    u12, source = _setup(tmp_path, monkeypatch)
    before = u12.read_bytes()
    _run(monkeypatch, "--canonical-input", source)
    root = tmp_path / "data/processed/u14"
    assert u12.read_bytes() == before
    assert len(list(root.glob("*.csv"))) == 26
    games = pd.read_csv(root / "cvyl_games.csv")
    assert games["division"].tolist() == ["U14 Boys"]
    assert games["game_id"].tolist() == pd.read_csv(source)["game_id"].tolist()
    assert set(pd.read_csv(root / "cvyl_elo_ratings.csv")["team"]) == {"Avon 14U", "Granby 14U"}
    assert len(pd.read_csv(root / "cvyl_team_games.csv")) == 2
    _run(monkeypatch, "--predict-team-a", "Avon 14U", "--predict-team-b", "Granby 14U")
    assert "Adaptive V5 prediction:" in capsys.readouterr().out
    assert u12.read_bytes() == before


def test_u14_scope_rejects_u12_inputs_and_cross_scope_overrides(tmp_path, monkeypatch):
    u12, _ = _setup(tmp_path, monkeypatch)
    before = u12.read_bytes()
    with pytest.raises(ValueError, match="Expected canonical games for U14 Boys only"):
        _run(monkeypatch, "--canonical-input", u12)
    with pytest.raises(SystemExit):
        _run(monkeypatch, "--canonical-input", u12, "--output", "data/processed/cvyl_games_custom.csv")
    with pytest.raises(SystemExit):
        _run(monkeypatch, "--canonical-input", u12, "--elo-ratings-output", "data/processed/another.csv")
    assert u12.read_bytes() == before
    assert not (tmp_path / "data/processed/u14").exists()


def _official_fetcher(season=2027, conflicting=False):
    base = rollover.DISCOVERY_URL
    conf = "https://www.cvyl.org/division/100"
    games_a = "https://www.cvyl.org/team/11/games"
    games_b = "https://www.cvyl.org/team/12/games"

    def box(opponent, venue="vs.", result="6:00 PM", label=""):
        return f"""
        <div class="box"><div class="col-2"><h1>Apr</h1><h1>1</h1></div>
        <h2 class="nomargin"><span class="small">{venue}</span>{opponent}</h2>
        <div class="text-center"><h3>{result}</h3><p>{label}</p></div></div>"""

    def page(team, boxes):
        return f'<html><head><title>{team} | Connecticut Valley Youth Lacrosse</title></head><body><h5>{season} BOYS</h5><h1>{team}</h1><h3>Game Schedule</h3>{boxes}</body></html>'

    # U12 and out-of-league teams must not contaminate U14. A practice
    # vs a verified opponent must not be confused with the real match.
    result_a = "8 - 4" if conflicting else "6:00 PM"
    result_b = "3 - 8" if conflicting else "6:00 PM"
    return lambda url: FetchedPage(url, {
        base: '<a href="/division/100">U14 Boys East</a><a href="/division/200">U12 Boys East</a>',
        conf: '<table><tr><th>Team</th><th>W</th></tr><tr><td><a href="/team/11">Avon 14U</a></td><td>0</td></tr><tr><td><a href="/team/12">Granby 14U</a></td><td>0</td></tr></table>',
        games_a: page("Avon 14U", box("Granby 14U", result=result_a) + box("Avon 12U", result="9 - 2") + box("Granby 14U", result="3 - 2", label="Practice")),
        games_b: page("Granby 14U", box("Avon 14U", venue="@", result=result_b)),
    }[url])


def test_verified_u14_discovery_filters_out_of_group_and_practice():
    candidate = rollover.prepare_season(
        2027, min_teams=2, team_aliases={}, age_group="U14 Boys",
        fetch=_official_fetcher(), as_of=date(2027, 4, 2),
    )
    assert candidate.division == "U14 Boys"
    assert candidate.excluded_observations == 1
    assert len(candidate.games) == 1
    assert candidate.games["status"].tolist() == ["scheduled"]
    assert candidate.games["home_team"].tolist() == ["Avon 14U"]
    assert candidate.games["away_team"].tolist() == ["Granby 14U"]


def test_conflicting_u14_final_reports_fail_closed():
    with pytest.raises(rollover.SeasonNotReady, match="Conflicting U14 score"):
        rollover.prepare_season(
            2027, min_teams=2, team_aliases={}, age_group="U14 Boys",
            fetch=_official_fetcher(conflicting=True), as_of=date(2027, 4, 2),
        )


def test_u14_rollover_preserves_both_scopes_and_archives_only_u14(tmp_path, monkeypatch, capsys):
    u12, source = _setup(tmp_path, monkeypatch)
    before = u12.read_bytes()
    _run(monkeypatch, "--canonical-input", source)
    u14 = tmp_path / "data/processed/u14/cvyl_games.csv"
    prior = u14.read_bytes()
    # Real season verification path with stale 2026 page labels: no writes.
    monkeypatch.setattr(rollover, "fetch_page", _official_fetcher(season=2026))
    _run(monkeypatch, "--refresh-season", 2027)
    assert "SEASON_REFRESH_STATUS=not_ready" in capsys.readouterr().out
    assert u14.read_bytes() == prior
    # Simulated new official schedules with no scores.
    monkeypatch.setattr(rollover, "fetch_page", _official_fetcher())
    _run(monkeypatch, "--refresh-season", 2027, "--season-check-only")
    assert "SEASON_REFRESH_STATUS=check_only" in capsys.readouterr().out
    assert u14.read_bytes() == prior
    _run(monkeypatch, "--refresh-season", 2027)
    assert "SEASON_REFRESH_STATUS=ready" in capsys.readouterr().out
    assert u12.read_bytes() == before
    assert pd.read_csv(u14)["season"].tolist() == [2027]
    assert pd.read_csv(u14)["status"].tolist() == ["scheduled"]
    assert pd.read_csv(u14.parent / "cvyl_power_ratings_v4_opponent_adjusted.csv").empty
    archive = tmp_path / "data/history/u14/cvyl_completed_games_2026_dashboard_rollover.csv"
    assert pd.read_csv(archive)["game_id"].tolist() == pd.read_csv(source)["game_id"].tolist()
    manifest = yaml.safe_load((tmp_path / "config/seasons/u14/2027.yml").read_text())
    assert len(manifest["sources"]) == 2
    assert all(row["division"] == "U14 Boys" for row in manifest["sources"])
    # The automation publish allowlist matches the real schedule-only
    # rollover output, not just mocked export filenames.
    publish = refresh_workflow.refresh_publish_paths(tmp_path, "u14", 2027)
    assert set(u14.parent.glob("*.csv")).issubset(publish)
    assert len(publish) == 28
    assert u12 not in publish
    with pytest.raises(ValueError, match="newer dashboard season"):
        _run(monkeypatch, "--canonical-input", source)
