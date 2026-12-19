from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import Any

import pandas as pd
import yaml

from cvyl_scraper.export import export_csv
from cvyl_scraper.power_rating_context import find_power_rating_row, power_rating_value
from cvyl_scraper.model_policy import ModelPolicy, load_model_policy, serving_power_probability


DEFAULT_COMPETITION_SIMULATION_CSV = "data/processed/cvyl_competition_simulation.csv"
DEFAULT_COMPETITION_SUMMARY_CSV = "data/processed/cvyl_competition_summary.csv"
VALID_COMPETITION_TYPES = {"playoffs", "tournament"}
DEFAULT_GAME_FORMAT = "standard"
DEFAULT_GAME_MINUTES = 48
DEFAULT_SCORING_ENVIRONMENT_MULTIPLIER = 1.0

COMPETITION_SIMULATION_COLUMNS = [
    "competition_name",
    "division_name",
    "round",
    "matchup_id",
    "team_a",
    "team_b",
    "team_a_win_probability",
    "team_b_win_probability",
    "expected_winner",
    "completed_winner",
    "upset_likelihood",
    "note",
]

COMPETITION_SUMMARY_COLUMNS = [
    "competition_name",
    "division_name",
    "team",
    "seed",
    "championship_probability",
    "round_advancement_probabilities",
    "expected_advancement_round",
    "most_likely_finalist",
    "finalist_probability",
]


@dataclass(frozen=True)
class MatchupConfig:
    matchup_id: str
    team_a: str
    team_b: str
    completed_winner: str | None = None
    team_a_source: str | None = None
    team_b_source: str | None = None


@dataclass(frozen=True)
class BracketRoundConfig:
    name: str
    matchups: list[MatchupConfig]


@dataclass(frozen=True)
class CompetitionConfig:
    competition_name: str
    competition_type: str
    division_name: str
    teams: list[str]
    seeds: dict[str, int]
    bracket_rounds: list[BracketRoundConfig]
    game_format: str = DEFAULT_GAME_FORMAT
    game_minutes: int = DEFAULT_GAME_MINUTES
    scoring_environment_multiplier: float = DEFAULT_SCORING_ENVIRONMENT_MULTIPLIER


def load_competition_config(path: str | Path) -> CompetitionConfig:
    with Path(path).open(encoding="utf-8") as file:
        payload = yaml.safe_load(file) or {}
    config = competition_config_from_dict(payload)
    validate_competition_config(config)
    return config


def save_competition_config(config: CompetitionConfig, path: str | Path) -> Path:
    validate_competition_config(config)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(competition_config_to_dict(config), file, sort_keys=False)
    return output_path


def competition_config_to_dict(config: CompetitionConfig) -> dict[str, Any]:
    return {
        "competition_name": config.competition_name,
        "competition_type": config.competition_type,
        "division_name": config.division_name,
        "teams": config.teams,
        "seeds": config.seeds,
        "game_format": config.game_format,
        "game_minutes": config.game_minutes,
        "scoring_environment_multiplier": config.scoring_environment_multiplier,
        "bracket_rounds": [
            {
                "name": bracket_round.name,
                "matchups": [
                    {
                        key: value
                        for key, value in {
                            "matchup_id": matchup.matchup_id,
                            "team_a": matchup.team_a,
                            "team_b": matchup.team_b,
                            "completed_winner": matchup.completed_winner,
                            "team_a_source": matchup.team_a_source,
                            "team_b_source": matchup.team_b_source,
                        }.items()
                        if value is not None
                    }
                    for matchup in bracket_round.matchups
                ],
            }
            for bracket_round in config.bracket_rounds
        ],
    }


def safe_competition_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().casefold()).strip("_")
    return slug or "competition"


def build_seeded_competition_config(
    *,
    competition_name: str,
    competition_type: str,
    division_name: str,
    seeded_teams: list[tuple[str, int]],
    game_format: str = DEFAULT_GAME_FORMAT,
    game_minutes: int = DEFAULT_GAME_MINUTES,
    scoring_environment_multiplier: float = DEFAULT_SCORING_ENVIRONMENT_MULTIPLIER,
) -> CompetitionConfig:
    validate_builder_inputs(
        competition_name=competition_name,
        competition_type=competition_type,
        division_name=division_name,
        seeded_teams=seeded_teams,
        game_minutes=game_minutes,
    )
    ordered = sorted(seeded_teams, key=lambda item: (item[1], item[0]))
    teams = [team for team, _seed in ordered]
    seeds = {team: int(seed) for team, seed in ordered}
    return CompetitionConfig(
        competition_name=competition_name.strip(),
        competition_type=competition_type.strip().casefold(),
        division_name=division_name.strip(),
        teams=teams,
        seeds=seeds,
        bracket_rounds=build_seeded_bracket_rounds(ordered),
        game_format=game_format,
        game_minutes=int(game_minutes),
        scoring_environment_multiplier=float(scoring_environment_multiplier),
    )


def validate_builder_inputs(
    *,
    competition_name: str,
    competition_type: str,
    division_name: str,
    seeded_teams: list[tuple[str, int]],
    game_minutes: int,
) -> None:
    if not competition_name.strip():
        raise ValueError("competition name is required.")
    if competition_type.strip().casefold() not in VALID_COMPETITION_TYPES:
        raise ValueError("competition type must be playoffs or tournament.")
    if not division_name.strip():
        raise ValueError("division name is required.")
    teams = [team.strip() for team, _seed in seeded_teams]
    if len(teams) < 2:
        raise ValueError("at least two teams are required.")
    if any(not team for team in teams):
        raise ValueError("all selected teams must have names.")
    if len(set(teams)) != len(teams):
        raise ValueError("duplicate teams are not allowed.")
    seeds = [int(seed) for _team, seed in seeded_teams]
    if sorted(seeds) != list(range(1, len(seeds) + 1)):
        raise ValueError("seeds must be unique and numbered from 1 through the number of teams.")
    if int(game_minutes) <= 0:
        raise ValueError("game length must be positive.")


def build_seeded_bracket_rounds(seeded_teams: list[tuple[str, int]]) -> list[BracketRoundConfig]:
    ordered = sorted(seeded_teams, key=lambda item: (item[1], item[0]))
    teams = [team for team, _seed in ordered]
    if len(teams) < 2:
        raise ValueError("at least two teams are required.")
    rounds: list[BracketRoundConfig] = []
    slots: list[tuple[str, str | None]] = [(team, None) for team in teams]
    main_size = 2 ** (len(teams).bit_length() - 1)
    play_in_count = len(teams) - main_size
    if play_in_count:
        bye_count = main_size - play_in_count
        play_ins = [
            MatchupConfig(f"r1_m{i + 1}", teams[bye_count + i], teams[-i - 1])
            for i in range(play_in_count)
        ]
        rounds.append(BracketRoundConfig("Play-in", play_ins))
        slots = slots[:bye_count] + [_winner_slot(matchup) for matchup in play_ins]

    while len(slots) >= 2:
        round_index = len(rounds) + 1
        matchup_count = len(slots) // 2
        matchups = [
            MatchupConfig(
                matchup_id=f"r{round_index}_m{index + 1}",
                team_a=slots[index][0],
                team_b=slots[-index - 1][0],
                team_a_source=slots[index][1],
                team_b_source=slots[-index - 1][1],
            )
            for index in range(matchup_count)
        ]
        rounds.append(BracketRoundConfig(name=round_name_for_matchups(matchup_count), matchups=matchups))
        slots = [_winner_slot(matchup) for matchup in matchups]
    return rounds


def _winner_slot(matchup: MatchupConfig) -> tuple[str, str]:
    return f"Winner of {matchup.matchup_id}", matchup.matchup_id


def round_name_for_matchups(matchup_count: int) -> str:
    if matchup_count > 4:
        return f"Round of {matchup_count * 2}"
    if matchup_count == 4:
        return "Quarterfinals"
    if matchup_count == 2:
        return "Semifinals"
    return "Championship"


def competition_config_from_dict(payload: dict[str, Any]) -> CompetitionConfig:
    rounds = [
        BracketRoundConfig(
            name=str(round_payload.get("name", "")).strip(),
            matchups=[
                MatchupConfig(
                    matchup_id=str(matchup.get("matchup_id", "")).strip(),
                    team_a=str(matchup.get("team_a", "")).strip(),
                    team_b=str(matchup.get("team_b", "")).strip(),
                    completed_winner=_optional_text(matchup.get("completed_winner")),
                    team_a_source=_optional_text(matchup.get("team_a_source")),
                    team_b_source=_optional_text(matchup.get("team_b_source")),
                )
                for matchup in round_payload.get("matchups", []) or []
            ],
        )
        for round_payload in payload.get("bracket_rounds", []) or []
    ]
    seeds_payload = payload.get("seeds", {}) or {}
    return CompetitionConfig(
        competition_name=str(payload.get("competition_name", "")).strip(),
        competition_type=str(payload.get("competition_type", "")).strip(),
        division_name=str(payload.get("division_name", "")).strip(),
        teams=[str(team).strip() for team in payload.get("teams", []) or []],
        seeds={str(team).strip(): int(seed) for team, seed in seeds_payload.items()},
        bracket_rounds=rounds,
        game_format=str(payload.get("game_format", DEFAULT_GAME_FORMAT)).strip() or DEFAULT_GAME_FORMAT,
        game_minutes=int(payload.get("game_minutes", DEFAULT_GAME_MINUTES)),
        scoring_environment_multiplier=float(
            payload.get(
                "scoring_environment_multiplier",
                DEFAULT_SCORING_ENVIRONMENT_MULTIPLIER,
            )
        ),
    )


def validate_competition_config(config: CompetitionConfig) -> None:
    if not config.competition_name:
        raise ValueError("competition_name is required.")
    if config.competition_type not in VALID_COMPETITION_TYPES:
        raise ValueError("competition_type must be playoffs or tournament.")
    if not config.division_name:
        raise ValueError("division_name is required.")
    if len(set(config.teams)) != len(config.teams):
        raise ValueError("teams must be unique.")
    if len(config.teams) < 2:
        raise ValueError("at least two teams are required.")
    if config.game_minutes <= 0:
        raise ValueError("game_minutes must be positive.")
    if config.scoring_environment_multiplier <= 0:
        raise ValueError("scoring_environment_multiplier must be positive.")

    team_set = set(config.teams)
    unknown_seed_teams = set(config.seeds) - team_set
    if unknown_seed_teams:
        raise ValueError(f"seeds include unknown teams: {sorted(unknown_seed_teams)}")

    matchup_ids: set[str] = set()
    entered_teams: set[str] = set()
    completed: dict[str, str] = {}
    previous_round: list[MatchupConfig] = []
    if not config.bracket_rounds:
        raise ValueError("at least one bracket_round is required.")
    if len(config.bracket_rounds[-1].matchups) != 1:
        raise ValueError("a single-elimination bracket must end with one championship matchup.")
    if len({round_.name for round_ in config.bracket_rounds}) != len(config.bracket_rounds):
        raise ValueError("bracket round names must be unique.")
    for bracket_round in config.bracket_rounds:
        if not bracket_round.name:
            raise ValueError("each bracket round requires a name.")
        if not bracket_round.matchups:
            raise ValueError(f"round {bracket_round.name} requires at least one matchup.")
        sources = bracket_round_sources(bracket_round, previous_round)
        consumed_sources = [source for pair in sources.values() for source in pair if source]
        if Counter(consumed_sources) != Counter(matchup.matchup_id for matchup in previous_round):
            raise ValueError(
                f"Round {bracket_round.name} must advance every prior matchup winner exactly once. "
                "Rebuild incomplete legacy brackets with the seeded builder."
            )
        for matchup in bracket_round.matchups:
            if not matchup.matchup_id:
                raise ValueError("each matchup requires matchup_id.")
            if matchup.matchup_id in matchup_ids:
                raise ValueError(f"duplicate matchup_id: {matchup.matchup_id}")
            matchup_ids.add(matchup.matchup_id)
            resolved = []
            for team, source in zip((matchup.team_a, matchup.team_b), sources[matchup.matchup_id]):
                if source is not None:
                    if team not in team_set and not team.casefold().startswith("winner of "):
                        raise ValueError(f"matchup {matchup.matchup_id} includes unknown team: {team}")
                    resolved.append(completed.get(source))
                    continue
                if team not in team_set:
                    raise ValueError(f"matchup {matchup.matchup_id} includes unknown team: {team}")
                if team in entered_teams:
                    raise ValueError(f"team {team} enters the bracket more than once.")
                entered_teams.add(team)
                resolved.append(team)
            if matchup.completed_winner is not None:
                if None in resolved or matchup.completed_winner not in resolved:
                    raise ValueError(
                        f"completed_winner for {matchup.matchup_id} requires both resolved matchup teams."
                    )
                completed[matchup.matchup_id] = matchup.completed_winner
        previous_round = bracket_round.matchups
    if entered_teams != team_set:
        raise ValueError("every configured team must enter the bracket exactly once.")


def bracket_round_sources(
    current: BracketRoundConfig, previous: list[MatchupConfig]
) -> dict[str, tuple[str | None, str | None]]:
    """Use explicit feeder IDs; infer mirrored pairing for complete legacy rounds."""
    previous_ids = [matchup.matchup_id for matchup in previous]
    explicit = any(
        matchup.team_a_source or matchup.team_b_source
        or matchup.team_a.casefold().startswith("winner of ")
        or matchup.team_b.casefold().startswith("winner of ")
        for matchup in current.matchups
    )
    legacy = not explicit and bool(previous) and len(previous) == 2 * len(current.matchups)
    result = {}
    for index, matchup in enumerate(current.matchups):
        if legacy:
            result[matchup.matchup_id] = (previous_ids[index], previous_ids[-index - 1])
        else:
            result[matchup.matchup_id] = (
                _source_id(matchup.team_a, matchup.team_a_source, previous_ids),
                _source_id(matchup.team_b, matchup.team_b_source, previous_ids),
            )
    return result


def _source_id(slot: str, explicit: str | None, previous_ids: list[str]) -> str | None:
    source = explicit
    if source is None and slot.casefold().startswith("winner of "):
        source = slot[len("winner of "):].strip()
        numbered = re.fullmatch(r"(?:prior matchup\s+)?(\d+)", source, flags=re.IGNORECASE)
        if numbered:
            index = int(numbered.group(1)) - 1
            source = previous_ids[index] if 0 <= index < len(previous_ids) else source
    if source is not None and source not in previous_ids:
        raise ValueError(f"Bracket slot references unknown prior matchup: {source}")
    return source


def _bracket_path(config: CompetitionConfig):
    previous: list[MatchupConfig] = []
    for bracket_round in config.bracket_rounds:
        sources = bracket_round_sources(bracket_round, previous)
        for matchup in bracket_round.matchups:
            yield bracket_round.name, matchup, sources[matchup.matchup_id]
        previous = bracket_round.matchups


def _resolve_simulated_matchup(
    matchup: MatchupConfig,
    sources: tuple[str | None, str | None],
    winners: dict[str, str],
) -> MatchupConfig:
    source_a, source_b = sources
    return MatchupConfig(
        matchup.matchup_id,
        winners[source_a] if source_a else matchup.team_a,
        winners[source_b] if source_b else matchup.team_b,
        matchup.completed_winner,
        source_a,
        source_b,
    )


def build_competition_simulation(
    config: CompetitionConfig,
    power_ratings: pd.DataFrame,
    *,
    simulations: int = 1000,
    random_seed: int = 42,
    policy: ModelPolicy | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    policy = policy or load_model_policy()
    validate_competition_config(config)
    deterministic_rows, expected_winners = deterministic_competition_advancement(config, power_ratings, policy=policy)
    monte_carlo = monte_carlo_competition_advancement(
        config,
        power_ratings,
        simulations=simulations,
        random_seed=random_seed,
        policy=policy,
    )
    summary = build_competition_summary(config, deterministic_rows, expected_winners, monte_carlo)
    return deterministic_rows, summary


def deterministic_competition_advancement(
    config: CompetitionConfig,
    power_ratings: pd.DataFrame,
    *,
    policy: ModelPolicy | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    policy = policy or load_model_policy()
    rows: list[dict[str, object]] = []
    expected_winners: dict[str, str] = {}
    validate_competition_config(config)
    for round_name, original_matchup, sources in _bracket_path(config):
        matchup = _resolve_simulated_matchup(original_matchup, sources, expected_winners)
        probability = matchup_win_probability(config, matchup.team_a, matchup.team_b, power_ratings, policy=policy)
        expected_winner = matchup.completed_winner or (
            matchup.team_a if probability >= 0.5 else matchup.team_b
        )
        expected_winners[matchup.matchup_id] = expected_winner
        rows.append(
            {
                "competition_name": config.competition_name,
                "division_name": config.division_name,
                "round": round_name,
                "matchup_id": matchup.matchup_id,
                "team_a": matchup.team_a,
                "team_b": matchup.team_b,
                "team_a_win_probability": probability,
                "team_b_win_probability": 1.0 - probability,
                "expected_winner": expected_winner,
                "completed_winner": matchup.completed_winner,
                "upset_likelihood": upset_likelihood(config, matchup, probability),
                "note": missing_team_note(matchup.team_a, matchup.team_b, power_ratings),
            }
        )
    return pd.DataFrame(rows, columns=COMPETITION_SIMULATION_COLUMNS), expected_winners


def matchup_win_probability(
    config: CompetitionConfig,
    team_a: str,
    team_b: str,
    power_ratings: pd.DataFrame,
    *,
    policy: ModelPolicy | None = None,
) -> float:
    return serving_power_probability(
        team_a, team_b, power_ratings, policy=policy,
        scoring_environment_multiplier=config.scoring_environment_multiplier,
    )


def monte_carlo_competition_advancement(
    config: CompetitionConfig,
    power_ratings: pd.DataFrame,
    *,
    simulations: int = 1000,
    random_seed: int = 42,
    policy: ModelPolicy | None = None,
) -> pd.DataFrame:
    policy = policy or load_model_policy()
    if simulations <= 0:
        raise ValueError("simulations must be positive.")
    validate_competition_config(config)
    generator = Random(random_seed)
    rows: list[dict[str, object]] = []
    path = list(_bracket_path(config))
    probabilities: dict[tuple[str, str], float] = {}
    for simulation_index in range(simulations):
        winners: dict[str, str] = {}
        for index, (round_name, original_matchup, sources) in enumerate(path):
            matchup = _resolve_simulated_matchup(original_matchup, sources, winners)
            pair = (matchup.team_a, matchup.team_b)
            if pair not in probabilities:
                probabilities[pair] = matchup_win_probability(config, *pair, power_ratings, policy=policy)
            winner = matchup.completed_winner or (
                matchup.team_a if generator.random() < probabilities[pair] else matchup.team_b
            )
            winners[matchup.matchup_id] = winner
            rows.append({
                "simulation": simulation_index,
                "round": round_name,
                "team": winner,
                "advanced": True,
                "champion": index == len(path) - 1,
                "matchup_id": matchup.matchup_id,
                "team_a": matchup.team_a,
                "team_b": matchup.team_b,
            })
    return pd.DataFrame(rows)


def build_competition_summary(
    config: CompetitionConfig,
    deterministic_rows: pd.DataFrame,
    expected_winners: dict[str, str],
    monte_carlo: pd.DataFrame,
) -> pd.DataFrame:
    del expected_winners
    final_round = config.bracket_rounds[-1].name
    finalists: tuple[str, ...] = ()
    finalist_counts: Counter[str] = Counter()
    final_game_count = 0
    if not monte_carlo.empty:
        final_games = monte_carlo[monte_carlo["round"] == final_round]
        final_game_count = len(final_games)
        finalist_counts.update(final_games["team_a"])
        finalist_counts.update(final_games["team_b"])
        finalist_pairs = Counter(
            tuple(sorted((a, b))) for a, b in zip(final_games["team_a"], final_games["team_b"])
        )
        if finalist_pairs:
            finalists = min(finalist_pairs, key=lambda pair: (-finalist_pairs[pair], pair))
    champion_counts = (
        monte_carlo[monte_carlo["champion"]]["team"].value_counts(normalize=True)
        if not monte_carlo.empty
        else pd.Series(dtype=float)
    )
    round_probabilities = round_advancement_probabilities(monte_carlo)
    deterministic_advancement = deterministic_advancement_round_by_team(deterministic_rows)
    rows = []
    for team in config.teams:
        rows.append(
            {
                "competition_name": config.competition_name,
                "division_name": config.division_name,
                "team": team,
                "seed": config.seeds.get(team),
                "championship_probability": float(champion_counts.get(team, 0.0)),
                "round_advancement_probabilities": round_probabilities.get(team, ""),
                "expected_advancement_round": deterministic_advancement.get(team, ""),
                "most_likely_finalist": team in finalists,
                "finalist_probability": finalist_counts[team] / final_game_count if final_game_count else 0.0,
            }
        )
    return pd.DataFrame(rows, columns=COMPETITION_SUMMARY_COLUMNS).sort_values(
        ["championship_probability", "seed", "team"],
        ascending=[False, True, True],
        na_position="last",
        ignore_index=True,
    )


def deterministic_advancement_round_by_team(deterministic_rows: pd.DataFrame) -> dict[str, str]:
    rounds: dict[str, str] = {}
    for _, row in deterministic_rows.iterrows():
        winner = str(row["expected_winner"])
        rounds[winner] = str(row["round"])
    return rounds


def round_advancement_probabilities(monte_carlo: pd.DataFrame) -> dict[str, str]:
    if monte_carlo.empty:
        return {}
    simulations = max(1, int(monte_carlo["simulation"].nunique()))
    counts = (
        monte_carlo.groupby(["team", "round"], as_index=False)
        .agg(advancements=("advanced", "sum"))
        .sort_values(["team", "round"])
    )
    counts["probability"] = counts["advancements"] / simulations
    output: dict[str, list[str]] = {}
    for _, row in counts.iterrows():
        output.setdefault(str(row["team"]), []).append(
            f"{row['round']}: {float(row['probability']):.1%}"
        )
    return {team: "; ".join(values) for team, values in output.items()}


def upset_likelihood(config: CompetitionConfig, matchup: MatchupConfig, team_a_probability: float) -> float:
    seed_a = config.seeds.get(matchup.team_a)
    seed_b = config.seeds.get(matchup.team_b)
    if seed_a is None or seed_b is None or seed_a == seed_b:
        return min(team_a_probability, 1.0 - team_a_probability)
    lower_seed_team_a = seed_a > seed_b
    return team_a_probability if lower_seed_team_a else 1.0 - team_a_probability


def missing_team_note(team_a: str, team_b: str, power_ratings: pd.DataFrame) -> str:
    missing = [team for team in [team_a, team_b] if team_power_rating(team, power_ratings) is None]
    if not missing:
        return ""
    return f"Missing Power Rating for: {', '.join(missing)}"


def team_power_rating(team: str, power_ratings: pd.DataFrame) -> float | None:
    return power_rating_value(find_power_rating_row(power_ratings, team))


def export_competition_simulation(
    config: CompetitionConfig,
    power_ratings: pd.DataFrame,
    simulation_output_path: str | Path = DEFAULT_COMPETITION_SIMULATION_CSV,
    summary_output_path: str | Path = DEFAULT_COMPETITION_SUMMARY_CSV,
    **kwargs: Any,
) -> tuple[Path, Path]:
    simulation, summary = build_competition_simulation(config, power_ratings, **kwargs)
    return export_csv(simulation, simulation_output_path), export_csv(summary, summary_output_path)


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None
