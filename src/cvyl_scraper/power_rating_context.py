from __future__ import annotations

import math

import pandas as pd

from cvyl_scraper.team_matching import normalize_team_key, resolve_team_name


POWER_COLUMNS = (
    ("power_rating_v4", "power_rank_v4"),
    ("power_rating_v3_recency", "power_rank_v3_recency"),
    ("power_rating_v2", "power_rank_v2"),
)


def find_power_rating_row(frame: pd.DataFrame | None, team: str) -> pd.Series | None:
    if frame is None or frame.empty or "team" not in frame.columns:
        return None
    name = resolve_team_name(team, frame["team"].dropna().unique())
    matches = frame[frame["team"].map(normalize_team_key) == normalize_team_key(name)]
    return matches.iloc[0] if not matches.empty else None


def power_rating_value(row: pd.Series | None) -> float | None:
    if row is not None:
        for rating, _rank in POWER_COLUMNS:
            value = pd.to_numeric(row.get(rating), errors="coerce")
            if pd.notna(value) and math.isfinite(float(value)):
                return float(value)
    return None


def power_rank_value(row: pd.Series | None) -> int | None:
    if row is not None:
        for rating, rank in POWER_COLUMNS:
            value = pd.to_numeric(row.get(rating), errors="coerce")
            if pd.notna(value) and math.isfinite(float(value)):
                rank_value = pd.to_numeric(row.get(rank), errors="coerce")
                return int(rank_value) if pd.notna(rank_value) and math.isfinite(float(rank_value)) else None
        # Some reporting tables intentionally contain only ranks.
        for _rating, rank in POWER_COLUMNS:
            rank_value = pd.to_numeric(row.get(rank), errors="coerce")
            if pd.notna(rank_value) and math.isfinite(float(rank_value)):
                return int(rank_value)
    return None
