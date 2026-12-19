from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
import yaml

from cvyl_scraper import cli, season_rollover as rollover
from cvyl_scraper.cleaning import build_canonical_games
from cvyl_scraper.scraping import FetchedPage


LEAGUE = rollover.DISCOVERY_URL
EAST = "https://www.cvyl.org/division/701"
CENTRAL = "https://www.cvyl.org/division/702"
ROOT = Path(__file__).resolve().parents[1]


def _league():
    return """
      <nav>
       <a href="/division/701">U12 Boys East</a>
       <a href="/division/701">U12 Boys East</a>
       <a href="/division/702">U12 Boys Central</a>
       <a href="/division/703">U12 Girls East</a>
       <a href="/division/704">U14 Boys East</a>
       <a href="https://example.com/division/705">U12 Boys Other</a>
       <a href="/team/700">Old Team 12U</a>
      </nav>
    """


def _standings(team, team_id):
    return f"""
      <nav><a href="/team/700">Old Team 12U</a></nav>
      <h3>Standings</h3>
      <table><tr><th>Team</th><th>W</th><th>L</th></tr>
      <tr><td><a href="/team/{team_id}">{team}</a></td><td>0</td><td>0</td></tr>
      </table>
    """


def _game_page(team, opponent, *, season=2027, result=None, away=False, old_title=False, game=True):
    title = (f"Connecticut Valley Youth Lacrosse | {team} | Boys Division | {season} BOYS"
             if old_title else f"{team} | Connecticut Valley Youth Lacrosse")
    box = f"""
      <div class="box"><div class="col-xs-2"><h1>Apr</h1><h1>25</h1></div>
      <h2 class="nomargin"><span class="small">{'@' if away else 'vs.'}</span> {opponent}</h2>
      <div class="text-center"><h3>{result or '6:00 PM'}</h3></div></div>
    """ if game else ""
    return f"<html><head><title>{title}</title></head><body><h5>{season} BOYS</h5><h1>{team}</h1><h3>Game Schedule</h3>{box}</body></html>"


def _fetcher(*, year_a=2027, year_b=2027, results=False, games=True, old_title=False):
    pages = {
        LEAGUE: _league(),
        EAST: _standings("West Hartford 12U Green", 801),
        CENTRAL: _standings("RHAM 12U", 802),
        "https://www.cvyl.org/team/801/games": _game_page(
            "West Hartford 12U Green", "RHAM 12U", season=year_a, result="7 - 4 (W)" if results else None,
            game=games, old_title=old_title),
        "https://www.cvyl.org/team/802/games": _game_page(
            "RHAM 12U", "West Hartford 12U Green", season=year_b, result="4 - 7 (L)" if results else None,
            away=True, game=games, old_title=old_title),
    }

    def fetch(url):
        return FetchedPage(url, pages[url])

    return fetch


def _candidate(**kwargs):
    return rollover.prepare_season(2027, min_teams=2, team_aliases={}, fetch=_fetcher(**kwargs), as_of=date(2027, 4, 26))


def test_discover_from_actual_division_standings_not_navigation():
    divisions = rollover.find_division_pages(_league(), LEAGUE)
    assert divisions == {EAST: "U12 Boys East", CENTRAL: "U12 Boys Central"}
    teams = rollover.find_division_teams(_standings("RHAM 12U", 802), CENTRAL, divisions[CENTRAL])
    assert len(teams) == 1
    assert teams[0].name == "RHAM 12U"
    assert teams[0].url == "https://www.cvyl.org/team/802/games"


@pytest.mark.parametrize("a,b", [(2026, 2026), (2027, 2026), (2026, 2027)])
def test_reject_stale_or_mixed_seasons(a, b):
    with pytest.raises(rollover.SeasonNotReady, match="expected explicit 2027 BOYS"):
        _candidate(year_a=a, year_b=b)


def test_missing_season_label_or_team_identity_refused():
    team = rollover.TeamPage("RHAM 12U", "U12 Boys East", "https://www.cvyl.org/team/802/games", EAST)
    missing = _game_page("RHAM 12U", "Opponent").replace("2027 BOYS", "BOYS")
    with pytest.raises(rollover.SeasonNotReady, match="found none"):
        rollover.verify_team_page(missing, team, 2027)
    wrong = _game_page("Wrong Team 12U", "Opponent")
    with pytest.raises(rollover.SeasonNotReady, match="identity"):
        rollover.verify_team_page(wrong, team, 2027)


def test_future_completed_scores_rejected():
    with pytest.raises(rollover.SeasonNotReady, match="completed scores dated in the future"):
        rollover.prepare_season(2027, min_teams=2, team_aliases={}, fetch=_fetcher(results=True), as_of=date(2027, 4, 1))


def test_no_schedule_and_incomplete_roster_are_safe_noops():
    with pytest.raises(rollover.SeasonNotReady, match="No target-season game"):
        _candidate(games=False)
    with pytest.raises(rollover.SeasonNotReady, match="Only 2 teams"):
        rollover.prepare_season(2027, min_teams=3, team_aliases={}, fetch=_fetcher())
    assert rollover.roster_floor(47) == 36


@pytest.mark.parametrize("old_title", [True, False])
def test_verified_fixtures_are_canonical_and_season_correct(old_title):
    candidate = _candidate(results=True, old_title=old_title)
    assert len(candidate.games) == 1
    row = candidate.games.iloc[0]
    assert str(row.game_date) == "2027-04-25"
    assert row.season == 2027
    assert row.home_team == "West Hartford 12U Green"
    assert row.away_team == "RHAM 12U"
    assert row.home_score == 7 and row.away_score == 4
    assert row.status == "completed"
    assert row.division == "U12 Boys"
    manifest = rollover.season_manifest(candidate)
    assert {s["league_division"] for s in manifest["sources"]} == {"U12 Boys East", "U12 Boys Central"}


def test_do_not_drop_current_completed_results_or_roll_back():
    existing = _candidate(results=True).games
    with pytest.raises(ValueError, match="remove 1 completed"):
        rollover.guard_existing_season(existing, _candidate())
    older = rollover.VerifiedSeason(existing.assign(season=2026), (), 2026)
    with pytest.raises(ValueError, match="newer dashboard"):
        rollover.guard_existing_season(existing, older)
    rollover.guard_existing_season(existing, _candidate(results=True))


def test_guard_large_published_schedule_against_partial_scrape():
    candidate = _candidate()
    existing = pd.concat([candidate.games.assign(game_date=f"2027-04-{day:02}") for day in range(1, 26)])
    with pytest.raises(ValueError, match="shrink the 2027 schedule"):
        rollover.guard_existing_season(existing, candidate)


def _configure_temp_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config/discovered_sources.yml").write_text(
        "sources:\n- name: old_a\n  url: https://www.cvyl.org/team/11/games\n- name: old_b\n  url: https://www.cvyl.org/team/12/games\n"
    )
    existing = _candidate(results=True).games.copy()
    # Rebuild a true previous season canonical row and deterministic ID.
    raw = existing.copy()
    raw["season"] = 2026
    raw["game_date"] = "2026-04-25"
    existing = build_canonical_games(raw)
    (tmp_path / "data/processed").mkdir(parents=True)
    existing.to_csv(tmp_path / "data/processed/cvyl_games.csv", index=False)
    (tmp_path / "data/history").mkdir()
    (tmp_path / "data/history/cvyl_completed_games_2026_snapshot.csv").write_text("original archive\n")
    monkeypatch.setattr(sys, "argv", ["cli", "--refresh-season", "2027", "--config", "config/discovered_sources.yml"])
    return existing


def test_cli_stale_preseason_leaves_all_outputs_unchanged(tmp_path, monkeypatch, capsys):
    _configure_temp_project(tmp_path, monkeypatch)
    before = (tmp_path / "data/processed/cvyl_games.csv").read_bytes()
    monkeypatch.setattr(rollover, "fetch_page", _fetcher(year_a=2026, year_b=2026))
    cli.main()
    assert "SEASON_REFRESH_STATUS=not_ready" in capsys.readouterr().out
    assert (tmp_path / "data/processed/cvyl_games.csv").read_bytes() == before
    assert not (tmp_path / "config/seasons").exists()
    assert list((tmp_path / "data/history").iterdir()) == [tmp_path / "data/history/cvyl_completed_games_2026_snapshot.csv"]


def test_cli_ready_check_only_does_not_write(tmp_path, monkeypatch, capsys):
    _configure_temp_project(tmp_path, monkeypatch)
    before = (tmp_path / "data/processed/cvyl_games.csv").read_bytes()
    monkeypatch.setattr(rollover, "fetch_page", _fetcher())
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--season-check-only"])
    cli.main()
    assert "SEASON_REFRESH_STATUS=check_only" in capsys.readouterr().out
    assert (tmp_path / "data/processed/cvyl_games.csv").read_bytes() == before
    assert not (tmp_path / "config/seasons").exists()


def test_cli_first_schedule_only_rollover_keeps_archive_and_models_separate(tmp_path, monkeypatch, capsys):
    existing = _configure_temp_project(tmp_path, monkeypatch)
    monkeypatch.setattr(rollover, "fetch_page", _fetcher())
    cli.main()
    assert "SEASON_REFRESH_STATUS=ready" in capsys.readouterr().out
    current = pd.read_csv(tmp_path / "data/processed/cvyl_games.csv")
    assert len(current) == 1
    assert current["season"].tolist() == [2027]
    assert current["status"].tolist() == ["scheduled"]
    assert pd.read_csv(tmp_path / "data/processed/cvyl_completed_games.csv").empty
    assert pd.read_csv(tmp_path / "data/processed/cvyl_team_games.csv").empty
    archive = pd.read_csv(tmp_path / "data/history/cvyl_completed_games_2026_dashboard_rollover.csv")
    assert archive["season"].tolist() == [2026]
    assert archive["game_id"].tolist() == existing.game_id.tolist()
    assert (tmp_path / "data/history/cvyl_completed_games_2026_snapshot.csv").read_text() == "original archive\n"
    manifest = yaml.safe_load((tmp_path / "config/seasons/2027.yml").read_text())
    assert len(manifest["sources"]) == 2
    old_archive = (tmp_path / "data/history/cvyl_completed_games_2026_dashboard_rollover.csv").read_bytes()
    cli.main()
    assert (tmp_path / "data/history/cvyl_completed_games_2026_dashboard_rollover.csv").read_bytes() == old_archive


def test_roster_change_report_names_and_divisions():
    candidate = _candidate()
    reference = [{"name": "rham_12u", "league_division": "U12 Boys East"}, {"name": "old_team"}]
    messages = rollover.describe_roster_changes(candidate, reference)
    assert "west_hartford_12u_green" in messages[0]
    assert "old_team" in messages[1]
    assert "rham_12u" in messages[2]


def test_archives_immutable_when_different(tmp_path):
    existing = _candidate(results=True).games.assign(season=2026)
    paths = rollover.archive_previous_seasons(existing, 2027, tmp_path)
    assert len(paths) == 1
    rollover.archive_previous_seasons(existing, 2027, tmp_path)
    with pytest.raises(ValueError, match="different contents"):
        rollover.archive_previous_seasons(existing.assign(home_score=99), 2027, tmp_path)


def test_u14_division_discovery_is_independent():
    divs = rollover.find_division_pages(_league(), LEAGUE, age_group="U14 Boys")
    assert divs == {"https://www.cvyl.org/division/704": "U14 Boys East"}
    url = next(iter(divs))
    teams = rollover.find_division_teams(_standings("RHAM 14U", 803), url, divs[url], age_group="U14 Boys")
    assert teams[0].name == "RHAM 14U"
    with pytest.raises(rollover.SeasonNotReady, match="Unexpected team"):
        rollover.find_division_teams(_standings("RHAM 12U", 803), url, divs[url], age_group="U14 Boys")
