from __future__ import annotations

import pandas as pd
import pytest

from cvyl_scraper.seasons import select_modeling_season


def test_select_modeling_season_uses_latest_available_season() -> None:
    games = pd.DataFrame(
        [
            {"season": 2026, "game_id": "old"},
            {"season": 2027, "game_id": "new-1"},
            {"season": 2027, "game_id": "new-2"},
        ]
    )

    selected, season = select_modeling_season(games)

    assert season == 2027
    assert selected["game_id"].tolist() == ["new-1", "new-2"]


def test_select_modeling_season_honors_explicit_season() -> None:
    games = pd.DataFrame(
        [
            {"season": "2026", "game_id": "old"},
            {"season": "2027", "game_id": "new"},
        ]
    )

    selected, season = select_modeling_season(games, requested_season=2026)

    assert season == 2026
    assert selected["game_id"].tolist() == ["old"]


def test_select_modeling_season_rejects_unavailable_season() -> None:
    games = pd.DataFrame([{"season": 2026, "game_id": "only"}])

    with pytest.raises(ValueError, match="Available seasons: 2026"):
        select_modeling_season(games, requested_season=2027)


def test_mixed_age_groups_require_explicit_selection():
    games = pd.DataFrame([
        {"season": 2026, "game_id": "u12", "division": "U12 Boys"},
        {"season": 2026, "game_id": "u14", "division": "U14 Boys"},
    ])
    with pytest.raises(ValueError, match="single age group"):
        select_modeling_season(games)
    selected, year = select_modeling_season(games, age_group="U14 Boys")
    assert year == 2026 and selected["game_id"].tolist() == ["u14"]
