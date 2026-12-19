"""Capture verified U14 team schedules as score-only evidence, outside live data."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import sys
import re
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvyl_scraper.season_rollover import (
    DISCOVERY_URL, find_division_pages, find_division_teams, verify_team_page,
)
from cvyl_scraper.scraping import fetch_page
from cvyl_scraper.parsing import _parse_crossbar_date, _parse_crossbar_result, _normalize_marker

SEASON = 2026
AGE_GROUP = "U14 Boys"
OUTPUT = ROOT / "data/history/u14/recovery_2026"


def text(node):
    return " ".join(node.get_text(" ", strip=True).split())


def extract_observations(html, team, season):
    """Only game facts; retain raw result text and explicit event labels for audit."""
    soup = BeautifulSoup(html, "html.parser")
    observations = []
    for box in soup.select("div.box"):
        dates = box.select("div.col-xs-2 h1, div.col-2 h1")
        opponent_heading = box.select_one("h2.nomargin")
        result = box.select_one("div.text-center h3")
        marker = opponent_heading.select_one("span.small") if opponent_heading else None
        if len(dates) < 2 or marker is None or result is None:
            continue
        game_date = _parse_crossbar_date(text(dates[0]), text(dates[1]), season)
        venue = _normalize_marker(text(marker))
        marker.extract()
        opponent = text(opponent_heading)
        result_text = text(result)
        scores = _parse_crossbar_result(result_text)
        if not game_date or not opponent or venue not in {"vs.", "@"}:
            continue
        labels = [text(tag) for tag in box.select("small, span.label, div.text-center h4, div.text-center h5")
                  if text(tag)]
        box_text = text(box)
        labels.extend(m.group(0) for m in re.finditer(r"\b(?:playoffs?|tournaments?|practice|scrimmage|jamboree)\b", box_text, re.I))
        # Inspect the event/score box only; no player or coach personal details.
        observations.append(dict(source_url=team.url, team=team.name, date=game_date,
                                 venue=venue, opponent=opponent, team_score=scores[0],
                                 opponent_score=scores[1], result_text=result_text,
                                 final=bool(re.search(r"\bFinal\b", box_text, re.I)) and scores[0] is not None,
                                 marker="; ".join(labels), game_time=scores[2]))
    return observations


def capture_team(team):
    page = fetch_page(team.url)
    verify_team_page(page.html, team, SEASON)
    return dict(title=team.name, url=team.url, league_division=team.league_division,
                division_url=team.division_url, season=SEASON,
                captured_at=datetime.now(ZoneInfo("America/New_York")).isoformat()), extract_observations(page.html, team, SEASON)


def main():
    root = fetch_page(DISCOVERY_URL)
    divisions = find_division_pages(root.html, root.url, age_group=AGE_GROUP)
    if not divisions:
        raise ValueError("No official U14 Boys divisions discovered.")
    teams = []
    def capture_division(item):
        url, name = item
        page = fetch_page(url)
        roster = find_division_teams(page.html, url, name, age_group=AGE_GROUP)
        if not roster:
            raise ValueError(f"No team roster found for {name}.")
        return name, roster

    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, roster in pool.map(capture_division, sorted(divisions.items())):
            print(f"{name}: {len(roster)} teams", flush=True)
            teams.extend(roster)
    if len({t.name for t in teams}) != len(teams) or len({t.url for t in teams}) != len(teams):
        raise ValueError("Duplicate U14 teams across division standings.")
    if OUTPUT.exists() and (OUTPUT / "source_pages.csv").exists():
        raise FileExistsError("Existing capture is immutable; use the archived observations.")
    pages, observations = [], []
    # Modest concurrency, public score pages only; abort on any failed verification.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, (page, rows) in enumerate(pool.map(capture_team, sorted(teams, key=lambda t: t.name)), 1):
            pages.append(page)
            observations.extend(rows)
            print(f"{index}/{len(teams)} {page['title']}: {len(rows)} schedule rows", flush=True)
    if not observations or not any(row["final"] for row in observations):
        raise ValueError("No verified final-score observations; refusing to save an empty archive.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pages).to_csv(OUTPUT / "source_pages.csv", index=False)
    pd.DataFrame(observations).to_csv(OUTPUT / "source_observations.csv", index=False)
    print(f"Captured {len(pages)} verified team pages and {len(observations)} observations.")


if __name__ == "__main__":
    main()
