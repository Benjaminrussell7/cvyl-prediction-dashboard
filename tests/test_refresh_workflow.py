from __future__ import annotations

import subprocess
import sys

import pandas as pd
import pytest
import yaml

from cvyl_scraper.cleaning import GAME_COLUMNS
from cvyl_scraper import refresh_workflow as workflow

SEASON = 2027


def canonical_games(group: str, season: int = SEASON) -> pd.DataFrame:
    age = "12U" if group == "u12" else "14U"
    row = dict.fromkeys(GAME_COLUMNS)
    row.update(
        game_id=f"{group}-test", game_date=f"{season}-04-10", season=season,
        division=workflow.AGE_GROUPS[group], home_team=f"Avon {age}", away_team=f"Granby {age}",
        raw_home_team=f"Avon {age}", raw_away_team=f"Granby {age}", status="scheduled",
        source_name="fixture", source_url="https://www.cvyl.org/fixture",
    )
    return pd.DataFrame([row], columns=GAME_COLUMNS)


def write_refresh_outputs(root, group, *, season=SEASON):
    directory = workflow.scoped(root / "data/processed", group)
    directory.mkdir(parents=True, exist_ok=True)
    for name in workflow.PROCESSED_FILES:
        (directory / name).write_text(f"test\n{group}\n")
    canonical_games(group, season).to_csv(directory / "cvyl_games.csv", index=False)
    manifest = workflow.scoped(root / "config/seasons", group) / f"{season}.yml"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(yaml.safe_dump({
        "season": season, "sources": [{"season": season, "division": workflow.AGE_GROUPS[group]}],
    }))
    history = workflow.scoped(root / "data/history", group)
    history.mkdir(parents=True, exist_ok=True)
    (history / "cvyl_completed_games_2026_dashboard_rollover.csv").write_text(f"{group} rollover")
    (history / "unrelated_research.csv").write_text("do not stage")


def write_monitor_outputs(root, group):
    directory = workflow.shadow_directory(root, group, SEASON)
    (directory / "snapshots").mkdir(parents=True, exist_ok=True)
    for name in ("scored_games", "metrics", "review"):
        (directory / f"latest_{name}.csv").write_text(f"{group} monitor")
    (directory / "latest_report.md").write_text(f"{group} report")
    (directory / "snapshots/forecasts_2027-04-01.csv").write_text(f"{group} snapshot")


@pytest.mark.parametrize("failed_group", ["u12", "u14"])
@pytest.mark.parametrize("failure", ["not_ready", "failed", "wrong_age", "missing_marker", "timeout"])
def test_one_league_can_publish_when_the_other_is_not_ready_or_fails(
    monkeypatch, tmp_path, failed_group, failure,
):
    stages = []
    monitored = []
    for group in workflow.AGE_GROUPS:
        write_refresh_outputs(tmp_path, group, season=2026)
    previous = workflow.scoped(tmp_path / "data/processed", failed_group) / "cvyl_games.csv"
    previous_content = previous.read_bytes()

    def run(command, root, *, timeout):
        if command[:3] == ["git", "add", "-f"]:
            stages.append(command[4:])
            return subprocess.CompletedProcess(command, 0, "")
        group = command[command.index("--age-group") + 1]
        if "run_shadow_monitor.py" in command[1]:
            monitored.append(group)
            write_monitor_outputs(root, group)
            return subprocess.CompletedProcess(command, 0, "SHADOW_MONITOR_STATUS=ready\n")
        if group == failed_group:
            if failure == "not_ready":
                return subprocess.CompletedProcess(command, 0, "SEASON_REFRESH_STATUS=not_ready\n")
            if failure == "timeout":
                raise subprocess.TimeoutExpired(command, timeout)
            # Simulate a failed process that partially replaced its outputs.
            write_refresh_outputs(root, group)
            if failure == "failed":
                return subprocess.CompletedProcess(command, 1, "partial write\n")
            if failure == "missing_marker":
                return subprocess.CompletedProcess(command, 0, "no status\n")
            wrong = "u14" if group == "u12" else "u12"
            canonical_games(wrong).to_csv(previous, index=False)
            return subprocess.CompletedProcess(command, 0, "SEASON_REFRESH_STATUS=ready\n")
        write_refresh_outputs(root, group)
        return subprocess.CompletedProcess(command, 0, "SEASON_REFRESH_STATUS=ready\n")

    monkeypatch.setattr(workflow, "run_command", run)
    results = {group: workflow.run_league(tmp_path, group, SEASON, check_only=False, stage=True)
               for group in workflow.AGE_GROUPS}
    successful_group = "u14" if failed_group == "u12" else "u12"
    assert results[successful_group].refresh == results[successful_group].monitor == "ready"
    assert results[failed_group].refresh == ("not_ready" if failure == "not_ready" else "failed")
    assert results[failed_group].monitor == "not_run"
    assert monitored == [successful_group]
    assert len(stages) == 1
    expected = workflow.refresh_publish_paths(tmp_path, successful_group, SEASON)
    expected += workflow.monitor_publish_paths(tmp_path, successful_group, SEASON)
    assert set(stages[0]) == {str(path.relative_to(tmp_path)) for path in expected}
    assert "unrelated_research.csv" not in " ".join(stages[0])
    if failure == "not_ready":
        assert previous.read_bytes() == previous_content


def test_monitor_failure_does_not_block_verified_data_publication(monkeypatch, tmp_path):
    stages = []

    def run(command, root, *, timeout):
        if command[0] == "git":
            stages.extend(command[4:])
            return subprocess.CompletedProcess(command, 0, "")
        if "run_shadow_monitor.py" in command[1]:
            write_monitor_outputs(root, "u14")  # partially written reports must not publish
            return subprocess.CompletedProcess(command, 1, "monitor crashed")
        write_refresh_outputs(root, "u14")
        return subprocess.CompletedProcess(command, 0, "SEASON_REFRESH_STATUS=ready\n")

    monkeypatch.setattr(workflow, "run_command", run)
    result = workflow.run_league(tmp_path, "u14", SEASON, check_only=False, stage=True)
    assert (result.refresh, result.monitor, result.failed) == ("ready", "failed", True)
    assert len(stages) == len(workflow.PROCESSED_FILES) + 2  # manifest and rollover archive
    assert not any("data/shadow" in path for path in stages)


def test_check_only_and_not_ready_never_stage_or_monitor(monkeypatch, tmp_path):
    def run(command, root, *, timeout):
        assert command[0] == sys.executable and "--season-check-only" in command
        status = "check_only" if "u12" in command else "not_ready"
        return subprocess.CompletedProcess(command, 0, f"SEASON_REFRESH_STATUS={status}\n")

    monkeypatch.setattr(workflow, "run_command", run)
    results = [workflow.run_league(tmp_path, group, SEASON, check_only=True, stage=False)
               for group in workflow.AGE_GROUPS]
    assert [r.refresh for r in results] == ["check_only", "not_ready"]
    assert not list(tmp_path.iterdir())


def test_missing_refresh_output_rejects_publish_even_if_ready(monkeypatch, tmp_path):
    def run(command, root, *, timeout):
        assert command[0] == sys.executable and "cvyl_scraper.cli" in command
        write_refresh_outputs(root, "u14")
        (root / "data/processed/u14/cvyl_power_v4_reliability.csv").unlink()
        return subprocess.CompletedProcess(command, 0, "SEASON_REFRESH_STATUS=ready\n")

    monkeypatch.setattr(workflow, "run_command", run)
    result = workflow.run_league(tmp_path, "u14", SEASON, check_only=False, stage=True)
    assert result.refresh == "failed" and result.monitor == "not_run"


def test_monitor_skip_does_not_publish_stale_report(monkeypatch, tmp_path):
    stages = []
    write_monitor_outputs(tmp_path, "u14")

    def run(command, root, *, timeout):
        if command[0] == "git":
            stages.extend(command[4:])
            return subprocess.CompletedProcess(command, 0, "")
        if "run_shadow_monitor.py" in command[1]:
            return subprocess.CompletedProcess(command, 0, "SHADOW_MONITOR_STATUS=skipped\n")
        write_refresh_outputs(root, "u14")
        return subprocess.CompletedProcess(command, 0, "SEASON_REFRESH_STATUS=ready\n")

    monkeypatch.setattr(workflow, "run_command", run)
    result = workflow.run_league(tmp_path, "u14", SEASON, check_only=False, stage=True)
    assert result.refresh == "ready" and result.monitor == "skipped"
    assert not any("data/shadow" in path for path in stages)


def test_workflow_returns_output_flag_to_publish_before_marking_failure(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["refresh_workflow", "--season", "2027", "--stage-for-publish"])
    output = tmp_path / "output"
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(workflow, "run_league", lambda root, group, season, **kwargs:
                        workflow.LeagueResult(group, "ready", "ready") if group == "u12"
                        else workflow.LeagueResult(group, "failed"))
    assert workflow.main() == 0
    assert output.read_text() == "failed=true\n"
    assert "| U12 Boys | ready | ready |" in summary.read_text()
    assert "| U14 Boys | failed | not_run |" in summary.read_text()


def test_actual_git_index_excludes_failed_league(monkeypatch, tmp_path):
    """Exercise git's real staging operation in a disposable checkout."""
    import shutil

    if not shutil.which("git"):
        pytest.skip("Git is not installed")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    real_runner = workflow.run_command
    for group in workflow.AGE_GROUPS:
        write_refresh_outputs(tmp_path, group, season=2026)
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=Test", "-c",
                    "user.email=test@example.invalid", "commit", "-qm", "baseline"], check=True)

    def run(command, root, *, timeout):
        if command[0] == "git":
            return real_runner(command, root, timeout=timeout)
        group = command[command.index("--age-group") + 1]
        if "run_shadow_monitor.py" in command[1]:
            return subprocess.CompletedProcess(command, 0, "SHADOW_MONITOR_STATUS=skipped\n")
        write_refresh_outputs(root, group)
        if group == "u12":
            return subprocess.CompletedProcess(command, 1, "failed after writing")
        return subprocess.CompletedProcess(command, 0, "SEASON_REFRESH_STATUS=ready\n")

    monkeypatch.setattr(workflow, "run_command", run)
    for group in workflow.AGE_GROUPS:
        workflow.run_league(tmp_path, group, SEASON, check_only=False, stage=True)
    staged = subprocess.check_output(["git", "-C", str(tmp_path), "diff", "--cached", "--name-only"],
                                     text=True).splitlines()
    dirty = subprocess.check_output(["git", "-C", str(tmp_path), "diff", "--name-only"],
                                    text=True).splitlines()
    assert "data/processed/u14/cvyl_games.csv" in staged
    assert "config/seasons/u14/2027.yml" in staged
    assert "data/processed/cvyl_games.csv" in dirty
    assert all("/u14/" in path for path in staged)


def test_live_monitor_separates_forecasts_and_actual_results(monkeypatch, tmp_path):
    from datetime import datetime, timezone
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(workflow.__file__).resolve().parents[2] / "modeling_lab"))
    import run_shadow_monitor as monitor
    from cvyl_scraper.shadow_monitor import read_snapshots

    class FrozenClock(datetime):
        current = datetime(2027, 4, 9, 15, tzinfo=timezone.utc)

        @classmethod
        def now(cls, tz=None):
            return cls.current.astimezone(tz)

    monkeypatch.setattr(monitor, "ROOT", tmp_path)
    monkeypatch.setattr(monitor, "DEFAULT_GAMES_CSV", tmp_path / "data/processed/cvyl_games.csv")
    monkeypatch.setattr(monitor, "datetime", FrozenClock)
    prior_calls = []
    def prior(games, season, explicit_path, *, age_group):
        prior_calls.append(age_group)
        assert games["division"].eq(age_group).all()
        return None, "fixture: no prior"
    monkeypatch.setattr(monitor, "load_previous_games", prior)

    for group in workflow.AGE_GROUPS:
        write_refresh_outputs(tmp_path, group)
        path = workflow.scoped(tmp_path / "data/processed", group) / "cvyl_games.csv"
        # Deliberately identical game IDs and dates across both scopes.
        canonical_games(group).assign(game_id="overlapping-id").to_csv(path, index=False)
        monkeypatch.setattr(sys, "argv", ["run_shadow_monitor.py", "--age-group", group,
                                        "--season", "2027", "--capture"])
        monitor.main()
        ledger = workflow.shadow_directory(tmp_path, group, SEASON) / "snapshots"
        locked = read_snapshots(ledger, expected_division=workflow.AGE_GROUPS[group], expected_season=SEASON)
        assert locked["game_id"].tolist() == ["overlapping-id"]
        assert locked["capture_date"].tolist() == ["2027-04-09"]
        assert locked["division"].tolist() == [workflow.AGE_GROUPS[group]]

    FrozenClock.current = datetime(2027, 4, 11, 15, tzinfo=timezone.utc)
    for group, scores in [("u12", (9, 3)), ("u14", (2, 8))]:
        path = workflow.scoped(tmp_path / "data/processed", group) / "cvyl_games.csv"
        games = pd.read_csv(path)
        games.loc[0, ["status", "home_score", "away_score"]] = ["completed", *scores]
        games.to_csv(path, index=False)
        monkeypatch.setattr(sys, "argv", ["run_shadow_monitor.py", "--age-group", group,
                                        "--season", "2027", "--capture"])
        monitor.main()
        directory = workflow.shadow_directory(tmp_path, group, SEASON)
        scored = pd.read_csv(directory / "latest_scored_games.csv")
        assert scored["division"].tolist() == [workflow.AGE_GROUPS[group]]
        assert scored["home_score"].tolist() == [scores[0]]
        assert scored["away_score"].tolist() == [scores[1]]
        assert scored["actual_home_result"].tolist() == [float(scores[0] > scores[1])]
        report = (directory / "latest_report.md").read_text()
        assert f"2027 {workflow.AGE_GROUPS[group]} model monitor" in report
        assert "## Score margin diagnostics" in report
        assert "No matched games with prior results for both teams." in report
        assert "Wethersfield 14U Navy watchlist" not in report

    assert prior_calls == ["U12 Boys", "U14 Boys", "U12 Boys", "U14 Boys"]
    # A U14 live invocation cannot point at the U12 ledger, even intentionally.
    monkeypatch.setattr(sys, "argv", ["run_shadow_monitor.py", "--age-group", "u14", "--season",
                                    "2027", "--capture", "--output-dir",
                                    str(workflow.shadow_directory(tmp_path, "u12", SEASON))])
    with pytest.raises(SystemExit):
        monitor.main()
    u12_ledger = workflow.shadow_directory(tmp_path, "u12", SEASON) / "snapshots"
    with pytest.raises(ValueError, match="different age group"):
        read_snapshots(u12_ledger, expected_division="U14 Boys", expected_season=SEASON)


def test_shadow_report_compares_margin_diagnostics_and_u14_watchlist(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(workflow.__file__).resolve().parents[2] / "modeling_lab"))
    import run_shadow_monitor as monitor

    scored = pd.DataFrame(
        [
            ("later", "2027-04-11", "Wethersfield 14U Navy", "Granby 14U", 1, 9, 5, 8, 4, 1, 5),
            ("earlier", "2027-04-10", "Avon 14U", "Wethersfield 14U Navy", 1, 7, 4, 2, 7, 5, 5),
            ("unobserved", "2027-04-09", "Wethersfield 14U Navy", "Newington 14U", 0, 4, 7, 6, 6, 6, 6),
        ],
        columns=[
            "game_id", "game_date", "home_team", "away_team", "min_prior_games", "home_score", "away_score",
            "current_score_home", "current_score_away", "score_challenger_home", "score_challenger_away",
        ],
    )
    report = "\n".join(monitor.score_diagnostic_lines(scored, age_group="U14 Boys"))
    assert "| current_score | 2 | 1 | 8.000 | 1 |" in report
    assert "| score_challenger | 2 | 1 | 3.000 | 1 |" in report
    assert "### Wethersfield 14U Navy watchlist" in report
    assert "4.000 for the current formula and 5.500 for the challenger" in report
    assert "| 2027-04-10 | Avon 14U vs Wethersfield 14U Navy | 7–4 | 2.00–7.00 | 5.00–5.00 | 8.000 | 3.000 |" in report
    assert report.index("2027-04-10") < report.index("2027-04-11")
    assert "Newington 14U" not in report

    early_report = "\n".join(monitor.score_diagnostic_lines(scored.iloc[:1], age_group="U14 Boys"))
    assert "| current_score | 1 | 0 | N/A | 0 |" in early_report
    u12_report = "\n".join(monitor.score_diagnostic_lines(scored, age_group="U12 Boys"))
    assert "Wethersfield 14U Navy watchlist" not in u12_report


def test_workflow_schedule_and_publish_order():
    from pathlib import Path
    source = Path(workflow.__file__).resolve().parents[2] / ".github/workflows/refresh-data.yml"
    document = yaml.load(source.read_text(), Loader=yaml.BaseLoader)
    assert document["on"]["schedule"] == [
        {"cron": "0 7,11,15,19,23 * 3-6 *", "timezone": "America/New_York"}
    ]
    assert document["on"]["workflow_dispatch"]["inputs"]["age_group"]["options"] == ["both", "u12", "u14"]
    steps = document["jobs"]["refresh-data"]["steps"]
    refresh = next(i for i, step in enumerate(steps) if step.get("id") == "refresh")
    publish = next(i for i, step in enumerate(steps) if "git push" in step.get("run", ""))
    report = next(i for i, step in enumerate(steps) if step.get("if") == "steps.refresh.outputs.failed == 'true'")
    assert refresh < publish < report
    assert "git add" not in steps[publish]["run"]
