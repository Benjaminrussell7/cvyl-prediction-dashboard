from __future__ import annotations

import pandas as pd


def select_modeling_season(
    games: pd.DataFrame,
    requested_season: int | None = None,
    *,
    age_group: str | None = None,
) -> tuple[pd.DataFrame, int]:
    """Return one season and age group; never aggregate different age groups."""
    if age_group is not None:
        if "division" not in games:
            raise ValueError("Cannot select an age group without division data.")
        games = games.loc[games["division"].eq(age_group)]
        if games.empty:
            raise ValueError(f"No games found for {age_group}.")
    if "season" not in games.columns:
        raise ValueError("Cannot select a modeling season without a season column.")
    if games.empty:
        raise ValueError("Cannot select a modeling season from an empty games table.")

    seasons = pd.to_numeric(games["season"], errors="coerce")
    valid_seasons = seasons.dropna().astype(int)
    if valid_seasons.empty:
        raise ValueError("Cannot select a modeling season because no valid seasons were found.")

    modeling_season = (
        int(requested_season)
        if requested_season is not None
        else int(valid_seasons.max())
    )
    selected = games.loc[seasons.eq(modeling_season)].copy().reset_index(drop=True)
    if selected.empty:
        available = ", ".join(str(value) for value in sorted(valid_seasons.unique()))
        raise ValueError(
            f"Requested modeling season {modeling_season} was not found. "
            f"Available seasons: {available}."
        )

    if "division" in selected:
        if selected["division"].isna().any() or selected["division"].nunique() != 1:
            raise ValueError("Select a single age group before modeling; mixed divisions are not allowed.")
    return selected, modeling_season
