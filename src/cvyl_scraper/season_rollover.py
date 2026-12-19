"""Discover and validate official season-specific sources before a refresh."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import ceil
from pathlib import Path
import re
from urllib.parse import urljoin, urlsplit
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup
import pandas as pd
import yaml

from cvyl_scraper.cleaning import build_canonical_games, normalize_team_name
from cvyl_scraper.data_quality import validate_canonical_games
from cvyl_scraper.discovery import is_boys_junior_division, is_boys_senior_division
from cvyl_scraper.models import Source
from cvyl_scraper.parsing import parse_schedule_page
from cvyl_scraper.scraping import fetch_page
from cvyl_scraper.source_config import safe_source_name


DISCOVERY_URL = "https://www.cvyl.org/leagues/boys-division/6110"
MIN_RETAINED_ROSTER_FRACTION = 0.75
SEASON_LABEL = re.compile(r"^(20\d{2})\s+BOYS(?:\s+LACROSSE(?:\s+SEASON)?)?$", re.I)
TEAM_PATH = re.compile(r"/teams?/(\d+)(?:/[^/]+)?/?$", re.I)
DIVISION_PATH = re.compile(r"/division/\d+/?$", re.I)


class SeasonNotReady(ValueError):
    """Official pages do not yet provide a complete, verified target season."""


@dataclass(frozen=True)
class TeamPage:
    name: str
    league_division: str
    url: str
    division_url: str


@dataclass(frozen=True)
class VerifiedSeason:
    games: pd.DataFrame
    teams: tuple[TeamPage, ...]
    season: int
    division: str = "U12 Boys"
    excluded_observations: int = 0


def _text(node) -> str:
    return " ".join(node.get_text(" ", strip=True).split())


def _official_path(href: str, page_url: str, pattern: re.Pattern) -> str | None:
    url = urlsplit(urljoin(page_url, href))
    if url.scheme != "https" or url.hostname not in {"cvyl.org", "www.cvyl.org"}:
        return None
    if not pattern.fullmatch(url.path):
        return None
    return "https://www.cvyl.org" + url.path.rstrip("/")


def _division_predicate(age_group: str):
    if age_group == "U12 Boys":
        return is_boys_junior_division
    if age_group == "U14 Boys":
        return is_boys_senior_division
    raise ValueError(f"Unsupported age group: {age_group!r}")


def find_division_pages(html: str, page_url: str, *, age_group: str = "U12 Boys") -> dict[str, str]:
    """Discover official age-group division links, not global-nav team links."""
    predicate = _division_predicate(age_group)
    soup = BeautifulSoup(html, "html.parser")
    divisions = {}
    for link in soup.find_all("a", href=True):
        name = _text(link)
        url = _official_path(link["href"], page_url, DIVISION_PATH)
        if url and predicate(name) and re.search(r"\bboys\b|\bjunior\b|\bsenior\b", name, re.I):
            if url in divisions and divisions[url].casefold() != name.casefold():
                raise SeasonNotReady(f"Conflicting division names for {url}")
            divisions[url] = name
    return divisions


def find_division_teams(
    html: str, division_url: str, division: str, *, age_group: str = "U12 Boys",
) -> list[TeamPage]:
    """Use actual division standings, not the site's mixed-season navigation."""
    _division_predicate(age_group)
    wrong_age = r"\b(?:girls?|u14|14u|u10|10u)\b" if age_group == "U12 Boys" else r"\b(?:girls?|u12|12u|u10|10u)\b"
    soup = BeautifulSoup(html, "html.parser")
    teams = {}
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if not rows:
            continue
        headers = [_text(cell).casefold() for cell in rows[0].find_all(["th", "td"])]
        if "team" not in headers or not ({"w", "wins", "win"} & set(headers)):
            continue
        index = headers.index("team")
        for row in rows[1:]:
            cells = row.find_all(["td", "th"], recursive=False)
            if len(cells) <= index:
                continue
            for link in cells[index].find_all("a", href=True):
                url = _official_path(link["href"], division_url, TEAM_PATH)
                name = _text(link)
                if not url or not name:
                    continue
                if re.search(wrong_age, name, re.I):
                    raise SeasonNotReady(f"Unexpected team in {division}: {name}")
                # Use the stable numeric team ID, regardless of optional slug.
                team_id = TEAM_PATH.fullmatch(urlsplit(url).path).group(1)
                games_url = f"https://www.cvyl.org/team/{team_id}/games"
                team = TeamPage(name, division, games_url, division_url)
                if games_url in teams and teams[games_url] != team:
                    raise SeasonNotReady(f"Conflicting team names on {division_url}")
                teams[games_url] = team
    return sorted(teams.values(), key=lambda team: team.name.casefold())


def verify_team_page(html: str, team: TeamPage, season: int) -> None:
    """Require an explicit season label and the discovered team identity."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    title_parts = [" ".join(part.split()) for part in title.split("|")]
    labels = list(title_parts)
    for node in soup.find_all(string=True):
        if node.find_parent(["nav", "header", "footer", "select", "script", "style"]):
            continue
        labels.append(" ".join(str(node).split()))
    # Also handle a season label split across nested inline elements.
    for tag in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "small", "span", "p"]):
        if not tag.find_parent(["nav", "header", "footer", "select"]):
            labels.append(_text(tag))
    years = {int(match.group(1)) for label in labels if (match := SEASON_LABEL.fullmatch(label))}
    if years != {season}:
        raise SeasonNotReady(
            f"{team.name}: expected explicit {season} BOYS label, found {sorted(years) or 'none'}."
        )
    headings = [_text(tag) for tag in soup.find_all("h1") if not tag.find_parent("nav")]
    if team.name.casefold() not in {part.casefold() for part in title_parts + headings}:
        raise SeasonNotReady(f"Team page identity does not match {team.name}: {team.url}")
    # A team home/profile or login page must not qualify as an empty schedule.
    if not any(_text(tag).casefold() == "game schedule" for tag in soup.find_all(["h1", "h2", "h3", "h4", "h5"])):
        raise SeasonNotReady(f"Verified Games heading missing for {team.name}: {team.url}")


def roster_floor(reference_count: int) -> int:
    return max(2, ceil(reference_count * MIN_RETAINED_ROSTER_FRACTION))


def reconcile_verified_roster_reports(
    raw: pd.DataFrame, teams: list[TeamPage], aliases: dict[str, str],
) -> tuple[pd.DataFrame, int]:
    """Filter non-roster opponents and fail closed on ambiguous final reports.

    The canonical generator remains unchanged. Check conflicting reciprocal
    observations before its deterministic drop-duplicates step, when the
    conflicting source evidence is still available.
    """
    roster = {team.name for team in teams}
    # A historical alias for a departed team cannot add it to the current roster.
    alias_map = {normalize_team_name(a): normalize_team_name(b) for a, b in aliases.items()}
    reports = raw.copy()
    def canonical(name):
        name = normalize_team_name(name)
        return alias_map.get(name, name)
    reports["_home"] = reports["home_team"].map(canonical)
    reports["_away"] = reports["away_team"].map(canonical)
    reports = reports.loc[
        reports["_home"].isin(roster) & reports["_away"].isin(roster)
        & reports["_home"].ne(reports["_away"])
    ].copy()
    excluded = len(raw) - len(reports)
    reports["_pair"] = [tuple(sorted((a, b))) for a, b in zip(reports["_home"], reports["_away"])]
    selected = []
    for (day, pair), group in reports.groupby(["game_date", "_pair"], sort=False):
        final = group["home_score"].notna() & group["away_score"].notna()
        if (group["home_score"].notna() ^ group["away_score"].notna()).any():
            raise SeasonNotReady(f"Half-scored U14 matchup: {day} {pair}.")
        if final.any():
            finals = group.loc[final]
            identities = finals[["_home", "_away", "home_score", "away_score"]].drop_duplicates()
            if len(identities) != 1 or group["game_time"].dropna().nunique() > 1:
                raise SeasonNotReady(f"Conflicting U14 score/time reports: {day} {pair}.")
            # The completed report supersedes an old scoreless listing;
            # keep the existing completed-game identity and canonical ID.
            selected.append(finals)
        else:
            if len(group[["_home", "_away"]].drop_duplicates()) != 1 or group["game_time"].dropna().nunique() > 1:
                raise SeasonNotReady(f"Conflicting U14 schedule reports: {day} {pair}.")
            if group["game_time"].notna().any():
                group = group.loc[group["game_time"].notna()]
            selected.append(group)
    filtered = pd.concat(selected, ignore_index=True) if selected else reports.iloc[:0]
    return filtered.drop(columns=["_home", "_away", "_pair"]), excluded


def prepare_season(
    season: int,
    *,
    min_teams: int,
    team_aliases: dict[str, str],
    discovery_url: str = DISCOVERY_URL,
    fetch=None,
    as_of: date | None = None,
    age_group: str = "U12 Boys",
) -> VerifiedSeason:
    """Retrieve a complete candidate without touching any local output."""
    fetch = fetch or fetch_page
    if not 2000 <= season <= 2100 or min_teams < 2:
        raise ValueError("Invalid season or minimum roster size.")
    root = fetch(discovery_url)
    divisions = find_division_pages(root.html, root.url, age_group=age_group)
    if not divisions:
        raise SeasonNotReady(f"No {age_group} divisions discovered.")
    teams_by_url = {}
    seen_names = set()
    for url, label in sorted(divisions.items()):
        page = fetch(url)
        teams = find_division_teams(page.html, url, label, age_group=age_group)
        if not teams:
            raise SeasonNotReady(f"No official standings teams published for {label}.")
        for team in teams:
            name = safe_source_name(team.name)
            if team.url in teams_by_url or name in seen_names:
                raise SeasonNotReady(f"Duplicate or ambiguous team across divisions: {team.name}.")
            teams_by_url[team.url] = team
            seen_names.add(name)
    if len(teams_by_url) < min_teams:
        raise SeasonNotReady(f"Only {len(teams_by_url)} teams discovered; require {min_teams}.")

    frames = []
    for team in sorted(teams_by_url.values(), key=lambda row: row.name.casefold()):
        page = fetch(team.url)
        verify_team_page(page.html, team, season)
        source = Source(safe_source_name(team.name), team.url, season, age_group)
        parsed = parse_schedule_page(page.html, source, league_only=age_group == "U14 Boys")
        if not parsed.empty:
            # Team identity is independently verified above. Guard against a
            # title-layout change causing the parser to pick a site label.
            if not (parsed["home_team"].str.casefold().eq(team.name.casefold()) |
                    parsed["away_team"].str.casefold().eq(team.name.casefold())).all():
                raise SeasonNotReady(f"Unexpected parsed matchup identity for {team.name}.")
            frames.append(parsed)
    if not frames:
        raise SeasonNotReady("No target-season game schedules have been posted.")
    raw = pd.concat(frames, ignore_index=True)
    excluded = 0
    if age_group == "U14 Boys":
        raw, excluded = reconcile_verified_roster_reports(raw, list(teams_by_url.values()), team_aliases)
    games = build_canonical_games(raw, team_aliases)
    if games.empty:
        raise SeasonNotReady("No valid target-season games have been posted.")
    validate_canonical_games(games)
    if not pd.to_numeric(games["season"], errors="coerce").eq(season).all() or not pd.to_datetime(games["game_date"]).dt.year.eq(season).all():
        raise SeasonNotReady("Parsed game season/date mismatch.")
    cutoff = as_of or datetime.now(ZoneInfo("America/New_York")).date()
    if (games["status"].eq("completed") & pd.to_datetime(games["game_date"]).dt.date.gt(cutoff)).any():
        raise SeasonNotReady("Official source contains completed scores dated in the future.")
    return VerifiedSeason(games, tuple(sorted(teams_by_url.values(), key=lambda t: t.name.casefold())), season, age_group, excluded)


def read_existing_games(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        return pd.DataFrame()
    games = pd.read_csv(path, dtype={"game_id": str})
    validate_canonical_games(games)
    return games


def _match_keys(games: pd.DataFrame) -> set[tuple]:
    return {
        (str(row.game_date)[:10], *sorted((row.home_team.casefold(), row.away_team.casefold())))
        for row in games.itertuples(index=False)
    }


def guard_existing_season(existing: pd.DataFrame, candidate: VerifiedSeason) -> None:
    """Never roll backwards or erase completed current-season matchup identities."""
    if existing.empty:
        return
    if "division" in existing and not existing["division"].eq(candidate.division).all():
        raise ValueError("Refusing to replace a different age group's dashboard data.")
    seasons = pd.to_numeric(existing["season"], errors="raise")
    if seasons.max() > candidate.season:
        raise ValueError("Refusing to replace a newer dashboard season.")
    current = existing.loc[seasons.eq(candidate.season)]
    old = current.loc[current["status"].eq("completed")]
    new = candidate.games.loc[candidate.games["status"].eq("completed")]
    missing = _match_keys(old) - _match_keys(new)
    if missing:
        raise ValueError(
            f"Refresh would remove {len(missing)} completed {candidate.season} matchup(s); "
            "review missing scores or team aliases before publishing."
        )
    old_count = len(_match_keys(current))
    new_count = len(_match_keys(candidate.games))
    if old_count >= 20 and new_count < ceil(old_count * MIN_RETAINED_ROSTER_FRACTION):
        raise ValueError(
            f"Refresh would shrink the {candidate.season} schedule from "
            f"{old_count} to {new_count} matchups; review before publishing."
        )


def archive_previous_seasons(existing: pd.DataFrame, season: int, history_dir: str | Path) -> list[Path]:
    """Save old completed games separately, creating but never overwriting archives."""
    if existing.empty:
        return []
    history_dir = Path(history_dir)
    previous = existing.loc[pd.to_numeric(existing["season"]).lt(season) & existing["status"].eq("completed")]
    paths = []
    for year, rows in previous.groupby("season"):
        history_dir.mkdir(parents=True, exist_ok=True)
        path = history_dir / f"cvyl_completed_games_{int(year)}_dashboard_rollover.csv"
        content = rows.to_csv(index=False)
        if path.exists():
            if path.read_text(encoding="utf-8") != content:
                raise ValueError(f"Rollover archive already exists with different contents: {path}")
        else:
            with path.open("x", encoding="utf-8", newline="") as handle:
                handle.write(content)
        paths.append(path)
    return paths


def season_manifest(candidate: VerifiedSeason) -> dict:
    return {
        "season": candidate.season,
        "sources": [
            {"name": safe_source_name(t.name), "team_name": t.name, "url": t.url,
             "season": candidate.season, "division": candidate.division,
             "league_division": t.league_division, "division_url": t.division_url}
            for t in candidate.teams
        ],
    }


def write_season_manifest(candidate: VerifiedSeason, directory: str | Path) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{candidate.season}.yml"
    path.write_text(yaml.safe_dump(season_manifest(candidate), sort_keys=False), encoding="utf-8")
    return path


def describe_roster_changes(candidate: VerifiedSeason, reference: list[dict]) -> list[str]:
    old = {row["name"]: row for row in reference}
    new = {row["name"]: row for row in season_manifest(candidate)["sources"]}
    added, removed = sorted(new.keys() - old.keys()), sorted(old.keys() - new.keys())
    changed = sorted(key for key in old.keys() & new.keys() if old[key].get("league_division") and
                     old[key]["league_division"] != new[key]["league_division"])
    return [
        f"Teams added: {', '.join(added) or 'none'}",
        f"Teams removed/renamed: {', '.join(removed) or 'none'}",
        f"Division changes: {', '.join(changed) or 'none verifiable from reference'}",
    ]
