"""Conservative historical result reconciliation from verified team-page observations."""
from __future__ import annotations

import re

import pandas as pd

from cvyl_scraper.cleaning import GAME_COLUMNS, build_canonical_games
from cvyl_scraper.data_quality import validate_canonical_games


def reconcile_team_observations(
    observations: pd.DataFrame,
    pages: pd.DataFrame,
    *,
    season: int,
    division: str,
    postseason_start: str,
    aliases: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return verified regular season, postseason window, and disposition audit.

    Use only the verified roster, exact names or explicit reviewed aliases;
    accepting a score requires an official final report and agreement among
    all final reports. No inferred scores, fuzzy team joins or league rounds.
    """
    aliases = aliases or {}
    roster = set(pages["title"])
    source_teams = dict(zip(pages["url"], pages["title"], strict=True))
    if len(roster) != len(pages) or len(source_teams) != len(pages):
        raise ValueError("Roster source URLs and team names must be unique.")
    if not pages["season"].eq(season).all():
        raise ValueError("Source pages must belong to the requested season.")
    if set(aliases.values()) - roster:
        raise ValueError("Aliases must target known teams.")
    if any(source_teams.get(r.source_url) != r.team for r in observations.itertuples()):
        raise ValueError("Observation team does not match verified source page.")

    groups = {}
    for r in observations.itertuples(index=False):
        a, b = r.team, aliases.get(r.opponent, r.opponent)
        key = (str(r.date), *sorted((a, b)))
        groups.setdefault(key, []).append(r)

    regular, postseason, audit = [], [], []
    for (day, team_a, team_b), reports in sorted(groups.items()):
        final = [r for r in reports if r.final and pd.notna(r.team_score) and pd.notna(r.opponent_score)]
        def scores_for(r):
            pair = (int(r.team_score), int(r.opponent_score))
            return pair if r.team == team_a else pair[::-1]
        score_pairs = {scores_for(r) for r in final}
        markers = "; ".join(sorted({str(r.marker) for r in reports if pd.notna(r.marker) and r.marker}))
        stage = "postseason_window" if day >= postseason_start else "regular_season"
        if re.search(r"\bplayoffs?\b", markers, re.I):
            stage = "confirmed_playoff"
        if re.search(r"\b(tournaments?|practice|scrimmage|jamboree)\b", markers, re.I):
            stage = "non_league"
        homes = {r.team if r.venue == "vs." else aliases.get(r.opponent, r.opponent) for r in final}
        disposition, reason = "excluded", ""
        if not day.startswith(f"{season}-"):
            reason = "Outside requested season"
        elif not final:
            reason = "No official final result"
        elif stage == "non_league":
            reason = "Explicit non-league event"
        elif team_a == team_b or not {team_a, team_b} <= roster:
            reason = "Opponent not a verified division team or same-team matchup"
        elif len(score_pairs) != 1:
            disposition, reason = "quarantined", "Conflicting final-score reports"
        elif len(homes) != 1:
            disposition, reason = "quarantined", "Conflicting home/away reports"
        else:
            winner = sorted(final, key=lambda r: (r.opponent not in roster, r.source_url))[0]
            home = next(iter(homes))
            away = team_b if home == team_a else team_a
            pair = next(iter(score_pairs))
            if min(pair) < 0:
                raise ValueError("Negative score in official final report.")
            raw_home = winner.team if winner.venue == "vs." else winner.opponent
            raw_away = winner.opponent if winner.venue == "vs." else winner.team
            home_score, away_score = pair if home == team_a else pair[::-1]
            row = dict(game_date=day, game_time=None, season=season, division=division,
                       home_team=raw_home, away_team=raw_away, home_score=home_score,
                       away_score=away_score, source_name=winner.team.casefold().replace(" ", "_"),
                       source_url=winner.source_url)
            (regular if stage == "regular_season" else postseason).append(row)
            disposition, reason = "accepted", "Official final score"
        audit.append(dict(game_date=day, team_a=team_a, team_b=team_b, stage=stage,
                          disposition=disposition, reason=reason, final_reports=len(final),
                          reporting_teams=len({r.team for r in final}),
                          observed_scores_team_a_b="; ".join(f"{a}-{b}" for a, b in sorted(score_pairs)),
                          markers=markers, source_urls="; ".join(sorted({r.source_url for r in reports}))))
    results = []
    for rows in (regular, postseason):
        frame = build_canonical_games(pd.DataFrame(rows), aliases) if rows else pd.DataFrame(columns=GAME_COLUMNS)
        if not frame.empty:
            validate_canonical_games(frame)
            if len(frame) != len(rows) or not frame["division"].eq(division).all():
                raise ValueError("Unexpected additional deduplication or division mismatch.")
        results.append(frame)
    return results[0], results[1], pd.DataFrame(audit)
