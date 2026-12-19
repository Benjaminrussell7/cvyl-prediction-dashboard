"""Rebuild the offline 2026 archive from captured official team-page observations.

No network requests or live dashboard writes. The original snapshot remains intact.
"""
from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvyl_scraper.cleaning import build_canonical_games, GAME_COLUMNS
from cvyl_scraper.data_quality import validate_canonical_games

HISTORY = ROOT / "data/history"
EVIDENCE = HISTORY / "recovery_2026"
# Existing configured short names plus recovery-specific names. Suffield B has
# two matching exact-name reports. Somers Juniors is grouped with the probable
# White team ONLY to flag the conflicting 4/15 records, never to publish a score.
ALIASES = {
    "Agawam": "Agawam 12U", "Granby": "Granby 12U",
    "Minnechaug": "Minnechaug 12U", "Newington": "Newington 12U",
    "RHAM": "RHAM 12U", "Somers Red": "Somers 12U Red",
    "Vernon": "Vernon 12U", "West Springfield": "West Springfield 12U",
    "South Hadley": "South Hadley 12U", "Tolland": "Tolland 12U",
    "West Hartford Green": "West Hartford 12U Green",
    "Suffield B": "Suffield 12U White", "Somers Juniors": "Somers 12U White",
    "Berkshires": "Berkshire",
}
POSTSEASON_WINDOW = "2026-06-01"


def normalized(name: str) -> str:
    return ALIASES.get(name, name)


def key(date: str, first: str, second: str) -> tuple[str, str, str]:
    return (date, *sorted((normalized(first), normalized(second))))


def oriented_score(first: str, second: str, a: int, b: int) -> tuple[int, int]:
    return (a, b) if normalized(first) < normalized(second) else (b, a)


def reconcile(observations: pd.DataFrame, pages: pd.DataFrame, original: pd.DataFrame):
    """Return regular-season games, postseason-window games and reconciliation audit."""
    names = set(pages["title"])
    source_names = dict(zip(pages["url"], pages["title"]))
    if len(source_names) != len(pages) or set(observations["source_url"]) - set(source_names):
        raise ValueError("Invalid source page inventory.")
    if any(source_names[r.source_url] != r.team for r in observations.itertuples()):
        raise ValueError("Observation team and source page disagree.")

    original_by_key: dict[tuple, list] = {}
    for row in original.itertuples():
        original_by_key.setdefault(key(row.game_date, row.home_team, row.away_team), []).append(row)

    grouped: dict[tuple, list] = {}
    for row in observations.itertuples(index=False):
        # Somers Red also has an exact-name May 27 game against Minnechaug
        # White, confirmed by that opponent. The shorthand entry is unscored.
        # Do not globally map Minnechaug to White.
        opponent = row.opponent
        if (row.date, row.team, opponent) == ("2026-05-27", "Somers 12U Red", "Minnechaug") and not row.final:
            opponent = "Minnechaug 12U White"
        grouped.setdefault(key(row.date, row.team, opponent), []).append(row)

    regular, postseason, audit = [], [], []
    for match, reports in sorted(grouped.items()):
        date, team_a, team_b = match
        finals = [r for r in reports if r.final and pd.notna(r.team_score) and pd.notna(r.opponent_score)]
        scores = {oriented_score(r.team, r.opponent, int(r.team_score), int(r.opponent_score)) for r in finals}
        markers = sorted({r.marker for r in reports if pd.notna(r.marker) and r.marker})
        old = original_by_key.get(match, [])
        stage = "postseason_window" if date >= POSTSEASON_WINDOW else "regular_season"
        if "Playoff" in " ".join(markers):
            stage = "confirmed_playoff"
        elif "Tournament" in " ".join(markers):
            stage = "tournament"
        elif "Practice" in " ".join(markers):
            stage = "practice"
        disposition = ""
        reason = ""
        selected = None
        home = ""
        if not finals:
            disposition, reason = "excluded", "No official final score reported"
        elif stage in {"practice", "tournament"}:
            disposition, reason = "excluded", "Explicit non-league event or unresolved tournament"
        elif team_a not in names or team_b not in names:
            disposition, reason = "excluded", "Opponent not confirmed as one of the 47 configured U12 teams"
        elif team_a == team_b:
            disposition, reason = "excluded", "Same-team matchup"
        elif len(scores) != 1:
            disposition, reason = "quarantined", "Conflicting score reports; no verified result selected"
        elif any(r.opponent == "Somers Juniors" for r in finals):
            disposition, reason = "quarantined", "Ambiguous opponent identity"
        else:
            # Prefer named, reciprocal reports over shorthand. Historical
            # orientation is a tie-break only when official sources disagree.
            def home_for(r):
                return r.team if r.venue == "vs." else normalized(r.opponent)

            exact = [r for r in finals if r.opponent in names]
            candidates = exact or finals
            homes = {home_for(r) for r in candidates}
            if len(homes) == 1:
                home = next(iter(homes))
                reason = "Official final score"
            elif len({r.home_team for r in old}) == 1 and old[0].home_team in homes:
                home = old[0].home_team
                reason = "Scores agree; official venues conflict, retained archived orientation"
            else:
                disposition, reason = "quarantined", "Home/away conflict without an archived tie-break"
            if home:
                selected = sorted((r for r in candidates if home_for(r) == home), key=lambda r: r.source_url)[0]
                if len({home_for(r) for r in finals}) > 1 and "venues conflict" not in reason:
                    reason += "; used exact-name reports over conflicting shorthand venue"
                away = team_b if home == team_a else team_a
                score_a, score_b = next(iter(scores))
                raw_home = selected.team if selected.venue == "vs." else selected.opponent
                raw_away = selected.opponent if selected.venue == "vs." else selected.team
                raw = {
                    "game_date": date, "game_time": None, "season": 2026, "division": "U12 Boys",
                    "home_team": raw_home, "away_team": raw_away,
                    "home_score": score_a if home == team_a else score_b,
                    "away_score": score_b if home == team_a else score_a,
                    "source_name": selected.team.lower().replace(" ", "_"),
                    "source_url": selected.source_url,
                }
                disposition = "accepted"
                (regular if stage == "regular_season" else postseason).append(raw)

        score_text = "; ".join(f"{a}-{b}" for a, b in sorted(scores))
        old_scores = {oriented_score(r.home_team, r.away_team, int(r.home_score), int(r.away_score)) for r in old}
        if disposition == "accepted":
            if not old:
                change = "new"
            elif old_scores != scores:
                change = "corrected_score"
            elif len(old) > 1:
                change = "collapsed_archived_alias_duplicate"
            else:
                change = "matched"
        else:
            change = "excluded_archived_result" if old else "not_in_archive"
        audit.append({
            "game_date": date, "team_a": team_a, "team_b": team_b, "stage": stage,
            "disposition": disposition, "reason": reason, "archive_change": change,
            "archived_rows": len(old), "archived_game_ids": "; ".join(str(r.game_id) for r in old),
            "final_reports": len(finals),
            "reporting_teams": len({r.team for r in finals}),
            "observed_scores_team_a_b": score_text,
            "archived_scores_team_a_b": "; ".join(f"{a}-{b}" for a,b in sorted(old_scores)),
            "home_team_selected": home, "markers": "; ".join(markers),
            "source_urls": "; ".join(sorted({r.source_url for r in reports})),
        })
    for match, old in original_by_key.items():
        if match not in grouped:
            audit.append({"game_date": match[0], "team_a": match[1], "team_b": match[2],
                          "disposition": "excluded", "reason": "Historical result no longer present on source pages",
                          "archive_change": "excluded_archived_result", "archived_rows": len(old),
                          "archived_game_ids": "; ".join(str(r.game_id) for r in old)})
    outputs = []
    recovered_ids = {}
    for rows in (regular, postseason):
        games = build_canonical_games(pd.DataFrame(rows), ALIASES) if rows else pd.DataFrame(columns=GAME_COLUMNS)
        if not games.empty:
            # The old export hashed missing time as NaN rather than an empty
            # string. Retain the existing ID for an exact historical identity;
            # use the unchanged canonical generator for genuinely new games.
            for idx, game in games.iterrows():
                match = key(str(game.game_date), game.home_team, game.away_team)
                exact_old = [r for r in original_by_key.get(match, [])
                             if {r.home_team, r.away_team} == {game.home_team, game.away_team}]
                if len(exact_old) == 1:
                    games.at[idx, "game_id"] = str(exact_old[0].game_id)
                recovered_ids[match] = games.at[idx, "game_id"]
            validate_canonical_games(games)
            assert len(games) == len(rows), "Unexpected additional canonical deduplication"
        outputs.append(games)
    for row in audit:
        row["recovered_game_id"] = recovered_ids.get((row["game_date"], row["team_a"], row["team_b"]), "")
    return outputs[0], outputs[1], pd.DataFrame(audit)


def main():
    observations = pd.read_csv(EVIDENCE / "source_observations.csv")
    pages = pd.read_csv(EVIDENCE / "source_pages.csv")
    original = pd.read_csv(HISTORY / "cvyl_completed_games_2026_snapshot.csv", dtype={"game_id": str})
    regular, postseason, audit = reconcile(observations, pages, original)
    regular.to_csv(HISTORY / "cvyl_completed_games_2026_recovered_regular_season.csv", index=False)
    postseason.to_csv(HISTORY / "cvyl_completed_games_2026_recovered_postseason_window.csv", index=False)
    audit.to_csv(EVIDENCE / "reconciliation_audit.csv", index=False)
    print(audit.groupby(["stage", "disposition", "archive_change"], dropna=False).size().to_string())
    print(f"Regular-season: {len(regular)}; postseason-window: {len(postseason)}")


if __name__ == "__main__":
    main()
