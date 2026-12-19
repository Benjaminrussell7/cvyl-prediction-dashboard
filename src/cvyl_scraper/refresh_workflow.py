"""Run independent verified league refreshes and stage only successful outputs.

The GitHub workflow owns the single commit/push. A clean no-op or a failed
league never stages its files, even if its subprocess partially wrote them.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

import pandas as pd
import yaml

from cvyl_scraper.data_quality import validate_canonical_games
from cvyl_scraper.league_scope import AGE_GROUPS, require_age_group
from cvyl_scraper.shadow_monitor import POLICY_VERSION


PROCESSED_FILES = (
    "cvyl_games.csv",
    "cvyl_completed_games.csv",
    "cvyl_scheduled_games.csv",
    "cvyl_team_games.csv",
    "cvyl_elo_ratings.csv",
    "cvyl_elo_history.csv",
    "cvyl_sos.csv",
    "cvyl_trends.csv",
    "cvyl_historical_snapshots.csv",
    "cvyl_power_ratings_v2.csv",
    "cvyl_power_ratings_v3_recency.csv",
    "cvyl_power_ratings_v4_opponent_adjusted.csv",
    "cvyl_model_comparison.csv",
    "cvyl_model_comparison_summary.csv",
    "cvyl_model_comparison_v3.csv",
    "cvyl_model_comparison_v3_summary.csv",
    "cvyl_calibration_power_rating.csv",
    "cvyl_model_comparison_v4_calibrated.csv",
    "cvyl_model_comparison_v4_calibrated_summary.csv",
    "cvyl_calibration_power_rating_v4.csv",
    "cvyl_model_comparison_power_v4.csv",
    "cvyl_model_comparison_power_v4_summary.csv",
    "cvyl_calibration_power_v4_opponent_adjusted.csv",
    "cvyl_power_v4_reliability.csv",
    "cvyl_backtest.csv",
    "cvyl_backtest_summary.csv",
)


@dataclass
class LeagueResult:
    group: str
    refresh: str
    monitor: str = "not_run"
    detail: str = ""
    report: Path | None = None

    @property
    def failed(self) -> bool:
        return self.refresh == "failed" or self.monitor == "failed"


def scoped(base: Path, group: str) -> Path:
    if group not in AGE_GROUPS:
        raise ValueError(f"Unknown league: {group}")
    return base / "u14" if group == "u14" else base


def shadow_directory(root: Path, group: str, season: int) -> Path:
    return scoped(root / "data" / "shadow", group) / str(season) / POLICY_VERSION


def require_publishable_files(root: Path, files: list[Path]) -> list[Path]:
    """Only existing, non-redirected paths inside the checkout are eligible."""
    for path in files:
        if not path.is_file() or path.resolve() != root.resolve() / path.relative_to(root):
            raise ValueError(f"Missing or redirected publish file: {path}")
    return files


def refresh_publish_paths(root: Path, group: str, season: int) -> list[Path]:
    directory = scoped(root / "data" / "processed", group)
    history = scoped(root / "data" / "history", group)
    manifest = scoped(root / "config" / "seasons", group) / f"{season}.yml"
    paths = [directory / name for name in PROCESSED_FILES] + [manifest]
    # Only direct rollover archives produced by the refresh. Do not recursively
    # stage a parent directory containing another league or research artifacts.
    paths += sorted(history.glob("cvyl_completed_games_*_dashboard_rollover.csv"))
    require_publishable_files(root, paths)
    games = pd.read_csv(directory / "cvyl_games.csv", dtype={"game_id": str})
    validate_canonical_games(games)
    require_age_group(games, AGE_GROUPS[group])
    if not pd.to_numeric(games["season"], errors="raise").eq(season).all():
        raise ValueError(f"Refreshed canonical games are not all from {season}.")
    inventory = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    if inventory["season"] != season or not inventory["sources"] or any(
        row["division"] != AGE_GROUPS[group] or row["season"] != season
        for row in inventory["sources"]
    ):
        raise ValueError(f"Refreshed manifest does not match {AGE_GROUPS[group]} {season}.")
    return paths


def monitor_publish_paths(root: Path, group: str, season: int) -> list[Path]:
    directory = shadow_directory(root, group, season)
    report = directory / "latest_report.md"
    paths = [directory / f"latest_{name}.csv" for name in ("scored_games", "metrics", "review")]
    paths += [report, *sorted((directory / "snapshots").glob("forecasts_*.csv"))]
    return require_publishable_files(root, paths)


def run_command(command: list[str], root: Path, *, timeout: int) -> subprocess.CompletedProcess:
    result = subprocess.run(command, cwd=root, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=timeout, check=False)
    print(result.stdout or "", flush=True)
    return result


def stage_files(root: Path, paths: list[Path]) -> None:
    # One exact git-add operation, never git add data/processed or data/history.
    result = run_command(
        ["git", "add", "-f", "--", *(str(path.relative_to(root)) for path in paths)],
        root, timeout=60,
    )
    if result.returncode:
        # A git/index failure is not a league-data failure. Abort publication
        # rather than committing an uncertain index.
        raise RuntimeError("Unable to stage validated refresh files.")


def run_league(
    root: Path, group: str, season: int, *, check_only: bool, stage: bool,
) -> LeagueResult:
    result = LeagueResult(group, "failed")
    command = [sys.executable, "-m", "cvyl_scraper.cli", "--age-group", group,
               "--refresh-season", str(season)]
    if check_only:
        command.append("--season-check-only")
    print(f"=== {AGE_GROUPS[group]} {season}: verified refresh ===", flush=True)
    try:
        process = run_command(command, root, timeout=900)
        if process.returncode:
            raise RuntimeError(f"Refresh exited with status {process.returncode}.")
        markers = [line.strip().split("=", 1)[1] for line in process.stdout.splitlines()
                   if line.strip().startswith("SEASON_REFRESH_STATUS=")]
        if len(markers) != 1 or markers[0] not in {"not_ready", "check_only" if check_only else "ready"}:
            raise ValueError(f"Unexpected refresh status markers: {markers!r}")
        result.refresh = markers[0]
        if result.refresh != "ready":
            return result
        paths = refresh_publish_paths(root, group, season)
    except Exception as exc:
        result.refresh = "failed"
        result.detail = f"{type(exc).__name__}: {exc}"
        print(result.detail, flush=True)
        return result

    try:
        monitor = run_command(
            [sys.executable, "modeling_lab/run_shadow_monitor.py", "--age-group", group,
             "--season", str(season), "--capture", "--skip-missing-season"], root, timeout=300,
        )
        if monitor.returncode:
            raise RuntimeError(f"Monitor exited with status {monitor.returncode}.")
        markers = [line.strip().split("=", 1)[1] for line in monitor.stdout.splitlines()
                   if line.strip().startswith("SHADOW_MONITOR_STATUS=")]
        if markers == ["ready"]:
            paths.extend(monitor_publish_paths(root, group, season))
            result.report = shadow_directory(root, group, season) / "latest_report.md"
            result.monitor = "ready"
        elif markers == ["skipped"]:
            result.monitor = "skipped"
        else:
            raise ValueError(f"Unexpected monitor status markers: {markers!r}")
    except Exception as exc:
        # Published game data does not depend on monitor success. A partial
        # monitor write is deliberately absent from the stage list.
        result.monitor = "failed"
        result.detail = f"{type(exc).__name__}: {exc}"
        print(result.detail, flush=True)

    if stage:
        stage_files(root, paths)
    return result


def render_summary(results: list[LeagueResult], season: int) -> str:
    lines = [f"# CVYL {season} independent league refresh", "",
             "| League | Data refresh | Shadow monitor |",
             "| --- | --- | --- |"]
    for result in results:
        lines.append(f"| {AGE_GROUPS[result.group]} | {result.refresh} | {result.monitor} |")
    for result in results:
        if result.detail:
            lines.extend(["", f"**{AGE_GROUPS[result.group]}:** {result.detail}"])
        if result.report:
            lines.extend(["", result.report.read_text(encoding="utf-8")])
    lines.extend(["", "Only successful league outputs are eligible for publication. "
                  "Not-ready seasons keep existing data; failures are reported after publication."])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, default=datetime.now(ZoneInfo("America/New_York")).year)
    parser.add_argument("--age-group", choices=["both", *AGE_GROUPS], default="both")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Verify readiness without writing or staging.")
    mode.add_argument("--stage-for-publish", action="store_true", help="Stage only validated outputs; never commit/push.")
    args = parser.parse_args()
    root = Path.cwd()
    groups = list(AGE_GROUPS) if args.age_group == "both" else [args.age_group]
    results = [run_league(root, group, args.season, check_only=args.check_only,
                          stage=args.stage_for_publish) for group in groups]
    summary = render_summary(results, args.season)
    print(summary, flush=True)
    failed = any(result.failed for result in results)
    if step_summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(step_summary, "a", encoding="utf-8") as file:
            file.write(summary)
    if output := os.environ.get("GITHUB_OUTPUT"):
        with open(output, "a", encoding="utf-8") as file:
            file.write(f"failed={str(failed).lower()}\n")
        # Commit successful leagues before a separate workflow step signals
        # refresh/monitor failures. Unexpected orchestrator errors still abort.
        return 0
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
