from __future__ import annotations

import pandas as pd
import pytest

from cvyl_scraper.cleaning import build_canonical_games
from cvyl_scraper.data_quality import DataQualityError, validate_canonical_games


def _raw_game(
    home_team: str = "West Hartford Green 12U",
    away_team: str = "Avon 12U",
    home_score: int | None = 8,
    away_score: int | None = 6,
) -> dict[str, object]:
    return {
        "game_date": "2027-04-10",
        "game_time": "10:00 AM",
        "season": 2027,
        "division": "U12 Boys",
        "home_team": home_team,
        "away_team": away_team,
        "home_score": home_score,
        "away_score": away_score,
        "source_name": "source",
        "source_url": "https://example.com",
    }


def test_validate_canonical_games_accepts_healthy_games() -> None:
    games = build_canonical_games(pd.DataFrame([_raw_game()]))

    validate_canonical_games(games)


def test_validate_canonical_games_rejects_site_heading_as_team() -> None:
    games = build_canonical_games(
        pd.DataFrame([_raw_game(home_team="Connecticut Valley Youth Lacrosse")])
    )

    with pytest.raises(DataQualityError, match="page labels were parsed as team names"):
        validate_canonical_games(games)


def test_validate_canonical_games_rejects_dominant_team_pattern() -> None:
    raw_games = [
        {
            **_raw_game(
                home_team="Unexpected Header",
                away_team=f"Opponent {index}",
            ),
            "game_date": f"2027-04-{index + 1:02d}",
        }
        for index in range(20)
    ]
    games = build_canonical_games(pd.DataFrame(raw_games))

    with pytest.raises(DataQualityError, match="appears in 50.0% of team slots"):
        validate_canonical_games(games)


def test_validate_canonical_games_rejects_half_scored_game() -> None:
    games = build_canonical_games(
        pd.DataFrame([_raw_game(home_score=8, away_score=None)])
    )

    with pytest.raises(DataQualityError, match="only one score"):
        validate_canonical_games(games)


def test_validate_canonical_games_rejects_negative_score() -> None:
    games = build_canonical_games(
        pd.DataFrame([_raw_game(home_score=-1, away_score=8)])
    )

    with pytest.raises(DataQualityError, match="negative score"):
        validate_canonical_games(games)


def test_validate_canonical_games_rejects_empty_refresh() -> None:
    games = build_canonical_games(pd.DataFrame())

    with pytest.raises(DataQualityError, match="no games were parsed"):
        validate_canonical_games(games)
