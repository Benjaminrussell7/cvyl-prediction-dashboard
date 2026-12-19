from __future__ import annotations

import pandas as pd

from cvyl_scraper.cleaning import GAME_COLUMNS


PLACEHOLDER_TEAM_NAMES = {
    "connecticut valley youth lacrosse",
    "games",
    "home",
    "schedule",
    "standings",
}
MIN_GAMES_FOR_DOMINANCE_CHECK = 20
MAX_TEAM_APPEARANCE_SHARE = 0.35


class DataQualityError(ValueError):
    """Raised when scraped games are unsafe to publish or model."""


def validate_canonical_games(games: pd.DataFrame) -> None:
    """Fail closed when canonical games do not look like a valid league data set."""
    problems: list[str] = []

    missing_columns = [column for column in GAME_COLUMNS if column not in games.columns]
    if missing_columns:
        problems.append(f"missing required columns: {', '.join(missing_columns)}")
        _raise_if_problems(problems)

    if games.empty:
        problems.append("no games were parsed")
        _raise_if_problems(problems)

    missing_game_id = (
        games["game_id"].isna().any()
        or games["game_id"].astype(str).str.strip().eq("").any()
    )
    if missing_game_id:
        problems.append("one or more games have a missing game_id")
    if games["game_id"].duplicated().any():
        problems.append("duplicate game_id values were found")

    home_team = games["home_team"].astype("string").str.strip()
    away_team = games["away_team"].astype("string").str.strip()
    missing_team = (
        home_team.isna().any()
        or away_team.isna().any()
        or home_team.eq("").any()
        or away_team.eq("").any()
    )
    if missing_team:
        problems.append("one or more games have a missing team name")
    if home_team.str.casefold().eq(away_team.str.casefold()).any():
        problems.append("one or more games list the same team on both sides")

    normalized_teams = pd.concat([home_team, away_team], ignore_index=True).str.casefold()
    placeholder_teams = sorted(
        set(normalized_teams.dropna()).intersection(PLACEHOLDER_TEAM_NAMES)
    )
    if placeholder_teams:
        problems.append(
            "page labels were parsed as team names: " + ", ".join(placeholder_teams)
        )

    if len(games) >= MIN_GAMES_FOR_DOMINANCE_CHECK:
        team_shares = normalized_teams.value_counts(normalize=True)
        if not team_shares.empty and float(team_shares.iloc[0]) > MAX_TEAM_APPEARANCE_SHARE:
            problems.append(
                f"{team_shares.index[0]!r} appears in {team_shares.iloc[0]:.1%} of team slots; "
                "this usually means a page heading was parsed as a team"
            )

    home_score = pd.to_numeric(games["home_score"], errors="coerce")
    away_score = pd.to_numeric(games["away_score"], errors="coerce")
    half_scored = home_score.notna() ^ away_score.notna()
    if half_scored.any():
        problems.append("one or more games have only one score")
    if (home_score.dropna() < 0).any() or (away_score.dropna() < 0).any():
        problems.append("one or more games have a negative score")

    status = games["status"].astype("string").str.strip().str.casefold()
    invalid_status = ~status.isin(["completed", "scheduled"])
    if invalid_status.any():
        problems.append("status must be completed or scheduled")
    if (status.eq("completed") & (home_score.isna() | away_score.isna())).any():
        problems.append("one or more completed games are missing scores")
    if (status.eq("scheduled") & (home_score.notna() | away_score.notna())).any():
        problems.append("one or more scheduled games already contain scores")

    seasons = pd.to_numeric(games["season"], errors="coerce")
    if seasons.isna().any():
        problems.append("one or more games have a missing or invalid season")
    elif seasons.mod(1).ne(0).any():
        problems.append("one or more games have a non-integer season")
    elif (~seasons.between(2000, 2100)).any():
        problems.append("one or more games have an implausible season")

    game_dates = pd.to_datetime(games["game_date"], errors="coerce")
    if game_dates.isna().any():
        problems.append("one or more games have a missing or invalid game date")

    _raise_if_problems(problems)


def _raise_if_problems(problems: list[str]) -> None:
    if problems:
        details = "\n- ".join(problems)
        raise DataQualityError(
            "CVYL data refresh stopped before dashboard or model files were overwritten:\n- "
            + details
        )
