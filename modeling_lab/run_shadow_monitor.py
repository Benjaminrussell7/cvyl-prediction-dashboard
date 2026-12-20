from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvyl_scraper.data_quality import validate_canonical_games
from cvyl_scraper.league_scope import AGE_GROUPS, require_age_group
from cvyl_scraper.model_policy import load_model_policy
from cvyl_scraper.seasons import select_modeling_season
from cvyl_scraper.shadow_monitor import (
    FIRST_PROSPECTIVE_SEASON,
    NY,
    POLICY_VERSION,
    REVIEW_POLICY_VERSION,
    SCORE_MODELS,
    build_replay_forecasts,
    capture_snapshot,
    join_results,
    read_snapshots,
    review_candidates,
    summarize_monitor,
)
from run_cold_start_experiment import load_previous_games


DEFAULT_GAMES_CSV = ROOT / "data" / "processed" / "cvyl_games.csv"
U14_WATCHLIST_TEAM = "Wethersfield 14U Navy"


def _format(value: object, fmt: str) -> str:
    return format(float(value), fmt) if pd.notna(value) else "N/A"


def score_diagnostic_lines(scored: pd.DataFrame, *, age_group: str) -> list[str]:
    lines = ["", "## Score margin diagnostics", ""]
    eligible = scored.loc[scored["min_prior_games"].gt(0)]
    if eligible.empty:
        return lines + ["No matched games with prior results for both teams."]

    actual_margin = eligible["home_score"] - eligible["away_score"]
    close_finish = actual_margin.abs().le(3)
    margin_errors = pd.DataFrame({
        model: (actual_margin - (eligible[f"{model}_home"] - eligible[f"{model}_away"])).abs()
        for model in SCORE_MODELS
    })
    lines.extend([
        "Uses matched games with prior results for both teams. Close finishes had a final margin of three goals or less.",
        "",
        "| Model | Eligible games | Close finishes | Close-finish margin MAE ↓ | Margin misses of 8+ goals ↓ |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for model in SCORE_MODELS:
        errors = margin_errors[model]
        lines.append(
            f"| {model} | {len(eligible)} | {int(close_finish.sum())} | "
            f"{_format(errors[close_finish].mean(), '.3f')} | {int(errors.ge(8).sum())} |"
        )

    if age_group != AGE_GROUPS["u14"]:
        return lines
    on_watchlist = eligible[["home_team", "away_team"]].eq(U14_WATCHLIST_TEAM).any(axis=1)
    if not on_watchlist.any():
        return lines
    watchlist = eligible.loc[on_watchlist].join(margin_errors).sort_values(["game_date", "game_id"])
    lines.extend([
        "", f"### {U14_WATCHLIST_TEAM} watchlist", "",
        f"Mean absolute margin error across the listed games (n={len(watchlist)}) was "
        f"{watchlist['current_score'].mean():.3f} for the current formula and "
        f"{watchlist['score_challenger'].mean():.3f} for the challenger.",
        "",
        "| Date | Matchup (home vs away) | Final score | Current score estimate | Challenger score estimate | Current margin error | Challenger margin error |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for game in watchlist.itertuples(index=False):
        lines.append(
            f"| {game.game_date} | {game.home_team} vs {game.away_team} | {game.home_score:g}–{game.away_score:g} | "
            f"{game.current_score_home:.2f}–{game.current_score_away:.2f} | "
            f"{game.score_challenger_home:.2f}–{game.score_challenger_away:.2f} | "
            f"{game.current_score:.3f} | {game.score_challenger:.3f} |"
        )
    return lines


def build_report(
    season: int, evidence: str, as_of: str, coverage: dict[str, object],
    summary: pd.DataFrame, reviews: pd.DataFrame, prior_source: str, *, age_group: str, scored: pd.DataFrame,
) -> str:
    policy = load_model_policy()
    lines = [
        f"# {season} {age_group} model monitor — {evidence}",
        "",
        f"- Review cutoff: {as_of} (completed dates strictly before this date).",
        f"- Frozen forecast policy: {POLICY_VERSION}. Review policy: {REVIEW_POLICY_VERSION}.",
        f"- Configured serving models: {policy.probability_label} / {policy.score_model}. Comparison baseline: Power V4 / current score formula.",
        f"- Previous-season input: {prior_source}.",
        f"- Observed completed games: {coverage['completed_games']}.",
        f"- Matched forecasts: {coverage['matched_forecasts']} / {coverage['completed_games']} "
        f"({_format(coverage['coverage'], '.1%')}); unmatched: {coverage['unmatched_games']}.",
        f"- Identity mismatches: {coverage['identity_mismatches']}.",
        "- Coverage is relative to recorded results; missing results in the league source cannot be inferred.",
        "- The V4 baseline uses neutral probabilities for unrated opponents, matching the dashboard's serving rule. "
        "The separate research V4 baseline uses zero ratings for unseen teams.",
        "- Score promotion comparisons only use games where both teams have played. "
        "The all-game score diagnostic uses a neutral fallback for unseen teams.",
        "",
    ]
    if evidence == "retrospective":
        lines.append("**Historical replay only — never eligible for promotion.**")
    else:
        lines.append("**Prospective evidence:** latest locked snapshot strictly before each game date. "
                     "The snapshot itself uses only results before its capture date.")
    lines.extend([
        "", "## Season probability metrics", "",
        "| Model | Scope | Games | Accuracy | Brier ↓ | Log loss ↓ |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    season_rows = summary[summary["period"].eq("season")]
    probability = season_rows[
        season_rows["family"].eq("probability") & season_rows["scope"].isin(["all", "prior_active"])
    ]
    for row in probability.itertuples(index=False):
        lines.append(
            f"| {row.model} | {row.scope} | {row.games} | {_format(row.winner_accuracy, '.1%')} | "
            f"{_format(row.brier_score, '.4f')} | {_format(row.log_loss, '.4f')} |"
        )
    lines.extend([
        "", "## Season score metrics (both teams observed)", "",
        "| Model | Games | Goals/team MAE ↓ | Margin MAE ↓ | Total MAE ↓ | V4 agreement |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    scoring = season_rows[season_rows["family"].eq("score") & season_rows["scope"].eq("both_observed")]
    for row in scoring.itertuples(index=False):
        lines.append(
            f"| {row.model} | {row.games} | {_format(row.team_goals_mae, '.3f')} | "
            f"{_format(row.margin_mae, '.3f')} | {_format(row.total_goals_mae, '.3f')} | "
            f"{_format(row.power_favorite_agreement, '.1%')} |"
        )
    lines.extend(score_diagnostic_lines(scored, age_group=age_group))
    lines.extend([
        "", "## Advisory checkpoints (promotion/retention uses settled weeks only)", "",
        "| Model | Scope | Matched to date | Settled games | Settled weeks | Primary error improvement (settled) | Decision |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ])
    for row in reviews.itertuples(index=False):
        lines.append(
            f"| {row.model} | {row.scope} | {row.matched_games_to_date} | {row.games} | {row.weeks} | "
            f"{_format(row.relative_improvement, '.1%')} | {row.decision} |"
        )
    lines.extend([
        "", "## Weekly results (week beginning Monday)", "",
        "| Week | Model | Games | Brier ↓ | Goals/team MAE ↓ | Margin MAE ↓ |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    weeks = summary[
        summary["period"].ne("season") & (
            (summary["family"].eq("probability") & summary["scope"].eq("all"))
            | (summary["family"].eq("score") & summary["scope"].eq("both_observed"))
        )
    ]
    for row in weeks.itertuples(index=False):
        lines.append(
            f"| {row.period} | {row.model} | {row.games} | {_format(row.brier_score, '.4f')} | "
            f"{_format(row.team_goals_mae, '.3f')} | {_format(row.margin_mae, '.3f')} |"
        )
    lines.extend([
        "", "## Review rules", "",
        "- Only the frozen policy's prospective snapshots qualify. Current, unfinished week counts for the initial checkpoint but not for promotion.",
        "- Unresolved forecast/result identity mismatches block review, even when coverage is otherwise sufficient.",
        "- Initial review at 20 matched games for V5, Adaptive V5 and the score challenger (scope-specific).",
        "- Adaptive V5 is the configured champion when selected; V4 remains a locked comparison and manual rollback option.",
        "- Manual promotion or retention/rollback review: at least 80% forecast coverage, 40 matched games over two settled game weeks "
        "(50 over three weeks for early-game faster-learning and active-prior challengers).",
        "- At least 3% lower primary error (Brier or per-team goal MAE), improvement in at least two of the last three settled game weeks.",
        "- Probability guardrails: no worse log loss and winner accuracy no more than one percentage point lower.",
        "- Score guardrails: no worse margin or total MAE and V4 favorite agreement no more than two points lower.",
        "- These are conservative operational review thresholds, not a statistical significance claim. "
        "No automatic promotion: serving changes require explicit edits to config/model_policy.yml. "
        "For the active Adaptive V5 model, retain_v5 and rollback_review are advisory results, never automatic actions.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Lock pregame forecasts and evaluate frozen shadow models.")
    parser.add_argument("--age-group", choices=AGE_GROUPS, help="Explicit league scope (default U12 for the default input).")
    parser.add_argument("--games", type=Path, help="Optional canonical input; must match the selected league.")
    parser.add_argument("--season", type=int)
    parser.add_argument("--prior-games", type=Path)
    parser.add_argument("--as-of", help="Historical review cutoff (YYYY-MM-DD); cannot backdate a live capture.")
    parser.add_argument("--output-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--capture", action="store_true", help="Create actual-date immutable forecasts, then evaluate.")
    mode.add_argument("--replay", action="store_true", help="Historical diagnostic only; no prospective ledger write.")
    parser.add_argument("--skip-missing-season", action="store_true", help="Successful no-op until the live season is present.")
    args = parser.parse_args()
    now = datetime.now(timezone.utc)
    today = now.astimezone(NY).date().isoformat()
    as_of = pd.Timestamp(args.as_of or today).date().isoformat()
    season = args.season or now.astimezone(NY).year
    if as_of > today:
        parser.error("Review cutoff cannot be in the future.")
    if args.capture:
        if as_of != today:
            parser.error("Live captures cannot be backdated.")
        if season < FIRST_PROSPECTIVE_SEASON or season != now.astimezone(NY).year:
            if args.skip_missing_season:
                print(f"No live {season} season yet; shadow monitor skipped.")
                print("SHADOW_MONITOR_STATUS=skipped")
                return
            parser.error("Live capture requires the current season (2027 or later).")
    default_games = DEFAULT_GAMES_CSV
    if args.age_group == "u14":
        default_games = default_games.parent / "u14" / default_games.name
    all_games = pd.read_csv(args.games or default_games, dtype={"game_id": str})
    validate_canonical_games(all_games)
    divisions = all_games["division"].unique()
    if len(divisions) != 1 or divisions[0] not in AGE_GROUPS.values():
        parser.error("Monitor input must contain exactly one supported age group.")
    age_group = AGE_GROUPS[args.age_group] if args.age_group else str(divisions[0])
    require_age_group(all_games, age_group)
    if args.capture:
        expected_input = DEFAULT_GAMES_CSV
        if age_group == "U14 Boys":
            expected_input = expected_input.parent / "u14" / expected_input.name
        if (args.games or default_games).resolve() != ROOT.resolve() / expected_input.relative_to(ROOT):
            parser.error("Live capture must use the selected league's canonical processed games.")
    if not pd.to_numeric(all_games["season"], errors="coerce").eq(season).any() and args.skip_missing_season:
        print(f"Season {season} not in refreshed data; monitor skipped.")
        print("SHADOW_MONITOR_STATUS=skipped")
        return
    games, _ = select_modeling_season(all_games, season)
    previous, prior_source = load_previous_games(all_games, season, args.prior_games, age_group=age_group)
    if args.replay:
        evidence = "retrospective"
        forecasts = build_replay_forecasts(games, previous, as_of=as_of)
        directory = args.output_dir or ROOT / "modeling_lab" / "outputs"
        if age_group == "U14 Boys" and args.output_dir is None:
            directory = directory / "u14"
        if directory.resolve().is_relative_to((ROOT / "data" / "shadow").resolve()):
            parser.error("Historical replays must never write into the prospective ledger.")
        stem = f"shadow_monitor_{season}_replay"
    else:
        if season < FIRST_PROSPECTIVE_SEASON:
            parser.error("Use --replay for the 2026 development season.")
        evidence = "prospective"
        shadow_root = ROOT / "data" / "shadow"
        if age_group == "U14 Boys":
            shadow_root = shadow_root / "u14"
        directory = shadow_root / str(season) / POLICY_VERSION
        if args.output_dir is not None and args.output_dir.resolve() != directory.resolve():
            parser.error("Prospective output directory is fixed to the selected league and season.")
        if directory.resolve() != ROOT.resolve() / directory.relative_to(ROOT):
            parser.error("Refusing a redirected prospective ledger directory.")
        ledger = directory / "snapshots"
        if ledger.resolve() != ROOT.resolve() / ledger.relative_to(ROOT):
            parser.error("Refusing a redirected prospective snapshot directory.")
        forecasts = read_snapshots(ledger, expected_division=age_group, expected_season=season)
        if args.capture:
            path, captured = capture_snapshot(games, previous, ledger, captured_at=now)
            print(f"Capture: {captured} new forecasts; snapshot: {path or 'none'}")
            forecasts = read_snapshots(ledger, expected_division=age_group, expected_season=season)
        stem = "latest"
    scored, coverage = join_results(forecasts, games, as_of=as_of, prospective=not args.replay)
    summary = summarize_monitor(scored, evidence=evidence)
    reviews = review_candidates(
        scored, coverage, evidence=evidence, as_of=as_of,
        active_probability_model=load_model_policy().probability_model,
    )
    directory.mkdir(parents=True, exist_ok=True)
    scored.to_csv(directory / f"{stem}_scored_games.csv", index=False)
    summary.to_csv(directory / f"{stem}_metrics.csv", index=False)
    reviews.to_csv(directory / f"{stem}_review.csv", index=False)
    report = build_report(
        season, evidence, as_of, coverage, summary, reviews, prior_source, age_group=age_group, scored=scored,
    )
    (directory / f"{stem}_report.md").write_text(report, encoding="utf-8")
    print(report)
    print("SHADOW_MONITOR_STATUS=ready")


if __name__ == "__main__":
    main()
