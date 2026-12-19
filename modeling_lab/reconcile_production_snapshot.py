"""Trace the quarantined October 2026 production rows to recovered evidence.

A legacy title parser replaced the source team with the site-wide league name.
This audit never promotes those malformed rows into the modeling table.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from recover_2026_archive import EVIDENCE, key

SNAPSHOT = EVIDENCE / "production_2026_10_06_unvalidated.csv"
OUTPUT = EVIDENCE / "production_2026_10_06_reconciliation.csv"
PLACEHOLDER = "Connecticut Valley Youth Lacrosse"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def score(value: str) -> str:
    return str(int(float(value))) if value else ""


def reconcile_production_rows() -> list[dict[str, str]]:
    pages = {row["url"]: row["title"] for row in read_rows(EVIDENCE / "source_pages.csv")}
    observations = defaultdict(list)
    for row in read_rows(EVIDENCE / "source_observations.csv"):
        observations[row["source_url"], row["date"], row["opponent"], row["venue"]].append(row)
    decisions = {
        (row["game_date"], row["team_a"], row["team_b"]): row
        for row in read_rows(EVIDENCE / "reconciliation_audit.csv")
    }
    results = []
    for row in read_rows(SNAPSHOT):
        is_home = row["home_team"] == PLACEHOLDER
        if is_home == (row["away_team"] == PLACEHOLDER):
            raise ValueError(f"Expected exactly one placeholder: {row['game_id']}")
        team = pages[row["source_url"]]
        opponent = row["raw_away_team"] if is_home else row["raw_home_team"]
        team_score, opp_score = (
            (row["home_score"], row["away_score"]) if is_home
            else (row["away_score"], row["home_score"])
        )
        venue = "vs." if is_home else "@"
        candidates = observations[row["source_url"], row["game_date"], opponent, venue]
        matched = [
            obs for obs in candidates
            if obs["team"] == team
            and (score(obs["team_score"]), score(obs["opponent_score"]))
            == (score(team_score), score(opp_score))
        ]
        if not matched:
            raise ValueError(f"No matching captured observation: {row['game_id']}")
        # Follow the reviewed special case in the original recovery.
        normalized_opponent = opponent
        if (row["game_date"], team, opponent) == ("2026-05-27", "Somers 12U Red", "Minnechaug") and not team_score:
            normalized_opponent = "Minnechaug 12U White"
        decision = decisions[key(row["game_date"], team, normalized_opponent)]
        results.append({
            "production_game_id": row["game_id"],
            "game_date": row["game_date"],
            "source_url": row["source_url"],
            "verified_source_team": team,
            "observed_opponent": opponent,
            "observed_team_score": team_score,
            "observed_opponent_score": opp_score,
            "production_status": row["status"],
            "stage": decision["stage"],
            "disposition": decision["disposition"],
            "reason": decision["reason"],
            "recovered_game_id": decision["recovered_game_id"],
        })
    return results


def main() -> None:
    rows = reconcile_production_rows()
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Traced all {len(rows)} production rows to captured official observations.")


if __name__ == "__main__":
    main()
