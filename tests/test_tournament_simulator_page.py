from __future__ import annotations

import importlib.util
from pathlib import Path

import altair as alt
import pandas as pd

from cvyl_scraper.competition import BracketRoundConfig, CompetitionConfig, MatchupConfig

PAGE_PATH = Path(__file__).resolve().parents[1] / "pages" / "4_Tournament_Simulator.py"
SPEC = importlib.util.spec_from_file_location("tournament_simulator_page", PAGE_PATH)
assert SPEC is not None
assert SPEC.loader is not None
tournament_page = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tournament_page)


def _config() -> CompetitionConfig:
    return CompetitionConfig(
        competition_name="Playoff Preview",
        competition_type="playoffs",
        division_name="Division A",
        teams=["Avon", "Granby", "RHAM", "Simsbury"],
        seeds={"Avon": 1, "Granby": 4, "RHAM": 2, "Simsbury": 3},
        bracket_rounds=[
            BracketRoundConfig(
                "Semifinals",
                [
                    MatchupConfig("sf1", "Avon", "Granby"),
                    MatchupConfig("sf2", "RHAM", "Simsbury", completed_winner="Simsbury"),
                ],
            ),
            BracketRoundConfig("Final", [MatchupConfig("final", "Avon", "RHAM")]),
        ],
    )


def _simulation() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "round": "Semifinals",
                "matchup_id": "sf1",
                "team_a": "Avon",
                "team_b": "Granby",
                "team_a_win_probability": 0.78,
                "team_b_win_probability": 0.22,
                "expected_winner": "Avon",
                "completed_winner": None,
                "upset_likelihood": 0.22,
                "note": "",
            },
            {
                "round": "Semifinals",
                "matchup_id": "sf2",
                "team_a": "RHAM",
                "team_b": "Simsbury",
                "team_a_win_probability": 0.54,
                "team_b_win_probability": 0.46,
                "expected_winner": "Simsbury",
                "completed_winner": "Simsbury",
                "upset_likelihood": 0.46,
                "note": "",
            },
            {
                "round": "Final",
                "matchup_id": "final",
                "team_a": "Avon",
                "team_b": "RHAM",
                "team_a_win_probability": 0.62,
                "team_b_win_probability": 0.38,
                "expected_winner": "Avon",
                "completed_winner": None,
                "upset_likelihood": 0.38,
                "note": "",
            },
        ]
    )


def _summary() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "team": "Avon",
                "seed": 1,
                "championship_probability": 0.58,
                "round_advancement_probabilities": "Semifinals: 78.0%; Final: 62.0%",
                "expected_advancement_round": "Final",
                "most_likely_finalist": True,
            },
            {
                "team": "RHAM",
                "seed": 2,
                "championship_probability": 0.24,
                "round_advancement_probabilities": "Semifinals: 54.0%; Final: 38.0%",
                "expected_advancement_round": "Semifinals",
                "most_likely_finalist": True,
            },
            {
                "team": "Simsbury",
                "seed": 3,
                "championship_probability": 0.12,
                "round_advancement_probabilities": "Semifinals: 46.0%",
                "expected_advancement_round": "",
                "most_likely_finalist": False,
            },
        ]
    )


def test_available_competition_configs_filters_yaml_files(tmp_path) -> None:
    (tmp_path / "a.yml").write_text("competition_name: A", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("competition_name: B", encoding="utf-8")
    (tmp_path / "ignore.txt").write_text("nope", encoding="utf-8")

    configs = tournament_page.available_competition_configs(tmp_path)

    assert [path.name for path in configs] == ["a.yml", "b.yaml"]


def test_competition_config_status_is_visible() -> None:
    assert tournament_page.competition_config_status([]) == "No saved competition configs found."
    assert tournament_page.competition_config_status([Path("one.yml")]) == "1 saved competition config found."
    assert tournament_page.competition_config_status(
        [Path("one.yml"), Path("two.yml")]
    ) == "2 saved competition configs found."


def test_builder_input_helpers_create_valid_config() -> None:
    config = tournament_page.competition_config_from_builder_inputs(
        competition_name="Builder Cup",
        competition_type_label="Tournament",
        division_name="U12 Blue",
        selected_teams=["Avon", "Granby", "RHAM", "Simsbury"],
        seed_values={"Avon": 1, "Granby": 4, "RHAM": 2, "Simsbury": 3},
        game_format_label="Running-time game",
        game_minutes=32,
    )

    assert config.competition_type == "tournament"
    assert config.game_format == "running_time"
    assert config.scoring_environment_multiplier == 0.75
    assert config.bracket_rounds[0].name == "Semifinals"


def test_builder_initial_teams_and_seeds_use_loaded_config() -> None:
    config = _config()

    teams, seeds = tournament_page.builder_initial_teams_and_seeds(
        config,
        ["Avon", "Granby", "RHAM", "Simsbury", "Other"],
    )

    assert teams == ["Avon", "Granby", "RHAM", "Simsbury"]
    assert seeds == {"Avon": 1, "Granby": 4, "RHAM": 2, "Simsbury": 3}


def test_reconcile_seed_values_keeps_existing_and_assigns_new_teams() -> None:
    selected = ["Avon", "RHAM", "New Team"]
    existing = {"Avon": 1, "Granby": 4, "RHAM": 2}

    seeds = tournament_page.reconcile_seed_values(selected, existing)

    assert seeds == {"Avon": 1, "RHAM": 2, "New Team": 3}


def test_reconcile_seed_values_removes_unselected_and_repairs_duplicate_existing_seeds() -> None:
    selected = ["Avon", "Granby", "RHAM"]
    existing = {"Avon": 1, "Granby": 1, "RHAM": 5, "Removed": 2}

    seeds = tournament_page.reconcile_seed_values(selected, existing)

    assert seeds == {"Avon": 1, "Granby": 2, "RHAM": 3}


def test_validate_seed_values_reports_dynamic_builder_errors() -> None:
    assert tournament_page.validate_seed_values(["Avon"], {"Avon": 1}) == ["Select at least two teams."]
    duplicate_seed_errors = tournament_page.validate_seed_values(
        ["Avon", "Granby"],
        {"Avon": 1, "Granby": 1},
    )
    missing_seed_errors = tournament_page.validate_seed_values(
        ["Avon", "Granby"],
        {"Avon": 1},
    )

    assert "Duplicate seeds are not allowed." in duplicate_seed_errors
    assert "Missing seed values for: Granby." in missing_seed_errors


def test_builder_seed_keys_are_team_specific_and_stable() -> None:
    config = _config()

    assert tournament_page.builder_seed_key(config, "Avon 12U") == tournament_page.builder_seed_key(config, "Avon 12U")
    assert tournament_page.builder_seed_key(config, "Avon 12U") != tournament_page.builder_seed_key(config, "Granby 12U")


def test_reconcile_seed_state_preserves_and_cleans_session_state(monkeypatch) -> None:
    state = {
        tournament_page.builder_seed_key(None, "Avon"): 2,
        tournament_page.builder_seed_key(None, "Removed"): 1,
    }
    monkeypatch.setattr(tournament_page.st, "session_state", state)

    seeds = tournament_page.reconcile_seed_state(["Avon", "Granby"], {"Avon": 1}, None)

    assert seeds == {"Avon": 2, "Granby": 1}
    assert tournament_page.builder_seed_key(None, "Removed") not in state
    assert state[tournament_page.builder_seed_key(None, "Avon")] == 2
    assert state[tournament_page.builder_seed_key(None, "Granby")] == 1


def test_reconcile_seed_state_is_idempotent(monkeypatch) -> None:
    class TrackingState(dict):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.writes = 0
            self.deletes = 0

        def __setitem__(self, key, value):
            self.writes += 1
            super().__setitem__(key, value)

        def __delitem__(self, key):
            self.deletes += 1
            super().__delitem__(key)

    state = TrackingState()
    monkeypatch.setattr(tournament_page.st, "session_state", state)

    first = tournament_page.reconcile_seed_state(["Avon", "Granby"], {"Avon": 1}, None)
    writes_after_first = state.writes
    deletes_after_first = state.deletes
    second = tournament_page.reconcile_seed_state(["Avon", "Granby"], {"Avon": 1}, None)

    assert first == second == {"Avon": 1, "Granby": 2}
    assert state.writes == writes_after_first
    assert state.deletes == deletes_after_first


def test_render_reactive_seed_controls_creates_control_for_each_selected_team(monkeypatch) -> None:
    calls: list[str] = []
    state: dict[str, int] = {}

    class FakeColumn:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

    def fake_columns(count):
        return [FakeColumn() for _ in range(count)]

    def fake_number_input(label, **kwargs):
        calls.append(label)
        return kwargs["value"]

    monkeypatch.setattr(tournament_page.st, "session_state", state)
    monkeypatch.setattr(tournament_page.st, "columns", fake_columns)
    monkeypatch.setattr(tournament_page.st, "number_input", fake_number_input)

    seeds = tournament_page.render_reactive_seed_controls(
        ["Avon", "Granby", "RHAM", "Simsbury", "Windsor"],
        {},
        None,
    )

    assert len(calls) == 5
    assert calls[-1] == "Seed: Windsor"
    assert seeds == {"Avon": 1, "Granby": 2, "RHAM": 3, "Simsbury": 4, "Windsor": 5}


def test_builder_helpers_fall_back_when_competition_module_lacks_new_helpers(monkeypatch) -> None:
    monkeypatch.delattr(tournament_page.competition, "build_seeded_competition_config", raising=False)
    monkeypatch.delattr(tournament_page.competition, "safe_competition_id", raising=False)
    monkeypatch.delattr(tournament_page.competition, "save_competition_config", raising=False)
    monkeypatch.delattr(tournament_page.competition, "competition_config_to_dict", raising=False)

    config = tournament_page.build_seeded_competition_config(
        competition_name="Fallback Cup",
        competition_type="playoffs",
        division_name="U12",
        seeded_teams=[("Avon", 1), ("Granby", 2)],
    )

    assert tournament_page.safe_competition_id("Fallback Cup!") == "fallback_cup"
    assert config.competition_name == "Fallback Cup"
    assert config.bracket_rounds[0].name == "Championship"
    assert tournament_page.competition_config_to_dict(config)["teams"] == ["Avon", "Granby"]


def test_builder_save_fallback_writes_valid_yaml(monkeypatch, tmp_path) -> None:
    monkeypatch.delattr(tournament_page.competition, "save_competition_config", raising=False)
    monkeypatch.delattr(tournament_page.competition, "competition_config_to_dict", raising=False)
    config = tournament_page.build_seeded_competition_config(
        competition_name="Fallback Save",
        competition_type="playoffs",
        division_name="U12",
        seeded_teams=[("Avon", 1), ("Granby", 2)],
    )

    path = tournament_page.save_competition_config(config, tmp_path / "fallback.yml")
    loaded = tournament_page.load_competition_config(path)

    assert loaded.competition_name == "Fallback Save"
    assert loaded.teams == ["Avon", "Granby"]


def test_builder_path_and_team_options_are_safe(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(tournament_page, "COMPETITIONS_DIR", tmp_path)

    path = tournament_page.competition_config_path("../Bad Name")
    teams = tournament_page.league_team_options(
        {
            "power_ratings": pd.DataFrame([{"team": "Granby"}, {"team": "Avon"}]),
            "ratings": pd.DataFrame([{"team": "Fallback"}]),
        }
    )

    assert path == tmp_path / "Bad Name.yml"
    assert teams == ["Avon", "Granby"]


def test_game_format_and_type_mapping() -> None:
    assert tournament_page.competition_type_from_label("Tournament") == "tournament"
    assert tournament_page.competition_type_from_label("Playoffs") == "playoffs"
    assert tournament_page.game_format_from_label("Running-time game") == "running_time"
    assert tournament_page.game_format_from_label("Standard game") == "standard"
    assert tournament_page.scoring_multiplier_from_game_format("Running-time game") == 0.75
    assert tournament_page.scoring_multiplier_from_game_format("Standard game") == 1.0


def test_save_builder_submission_handles_overwrite_and_validation(monkeypatch, tmp_path) -> None:
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(tournament_page, "COMPETITIONS_DIR", tmp_path)
    monkeypatch.setattr(tournament_page.st, "success", lambda text: calls.append(("success", text)))
    monkeypatch.setattr(tournament_page.st, "error", lambda text: calls.append(("error", text)))

    saved = tournament_page.save_builder_submission(
        competition_name="Builder Cup",
        competition_type_label="Playoffs",
        division_name="U12",
        selected_teams=["Avon", "Granby"],
        seed_values={"Avon": 1, "Granby": 2},
        game_format_label="Standard game",
        game_minutes=48,
        filename="builder_cup.yml",
        overwrite=True,
    )
    blocked = tournament_page.save_builder_submission(
        competition_name="Builder Cup",
        competition_type_label="Playoffs",
        division_name="U12",
        selected_teams=["Avon", "Granby"],
        seed_values={"Avon": 1, "Granby": 2},
        game_format_label="Standard game",
        game_minutes=48,
        filename="builder_cup.yml",
        overwrite=False,
    )
    invalid = tournament_page.save_builder_submission(
        competition_name="Bad",
        competition_type_label="Playoffs",
        division_name="U12",
        selected_teams=["Avon"],
        seed_values={"Avon": 1},
        game_format_label="Standard game",
        game_minutes=48,
        filename="bad.yml",
        overwrite=True,
    )

    assert saved == tmp_path / "builder_cup.yml"
    assert blocked is None
    assert invalid is None
    assert any(kind == "success" for kind, _text in calls)
    assert sum(1 for kind, _text in calls if kind == "error") == 2


def test_simulation_depth_runs_use_friendly_options() -> None:
    assert tournament_page.simulation_depth_runs("Quick") == 300
    assert tournament_page.simulation_depth_runs("Standard recommended") == 1000
    assert tournament_page.simulation_depth_runs("Deep") == 5000
    assert tournament_page.simulation_depth_runs("Unknown") == 1000


def test_simulation_settings_include_seed_depth_and_config_path() -> None:
    settings = tournament_page.simulation_settings(
        config_path=Path("config/competitions/example.yml"),
        depth_label="Deep",
        random_seed=123,
        config=_config(),
    )

    assert settings["config_path"] == "config/competitions/example.yml"
    assert settings["config_signature"] == tournament_page.competition_simulation_signature(_config())
    assert settings["depth_label"] == "Deep"
    assert settings["runs"] == 5000
    assert settings["random_seed"] == 123


def test_simulation_settings_changed_detects_stale_results(monkeypatch) -> None:
    settings = tournament_page.simulation_settings(
        config_path=Path("config/competitions/example.yml"),
        depth_label="Standard recommended",
        random_seed=42,
        config=_config(),
    )
    state = {tournament_page.SIMULATION_SETTINGS_KEY: settings.copy()}
    monkeypatch.setattr(tournament_page.st, "session_state", state)

    assert tournament_page.simulation_settings_changed(settings) is False

    changed = settings.copy()
    changed["random_seed"] = 99
    assert tournament_page.simulation_settings_changed(changed) is True

    changed_config = settings.copy()
    changed_config["config_signature"] = ("different",)
    assert tournament_page.simulation_settings_changed(changed_config) is True
    assert tournament_page.simulation_results_changed_due_to_bracket(changed_config) is True

    changed_depth = settings.copy()
    changed_depth["depth_label"] = "Deep"
    changed_depth["runs"] = 5000
    changed_depth["config_signature"] = ("different",)
    assert tournament_page.simulation_results_changed_due_to_bracket(changed_depth) is True


def test_simulation_inputs_changed_when_power_ratings_refresh(monkeypatch) -> None:
    config = _config()
    ratings = pd.DataFrame({"team": config.teams, "power_rating_v4": [1.0, 0.0, -1.0, 0.0]})
    kwargs = {"config_path": Path("example.yml"), "depth_label": "Quick",
              "random_seed": 42, "config": config}
    previous = tournament_page.simulation_settings(**kwargs, power_ratings=ratings)
    monkeypatch.setattr(tournament_page.st, "session_state", {
        tournament_page.SIMULATION_SETTINGS_KEY: previous,
    })
    assert not tournament_page.simulation_inputs_changed(previous)
    ratings.loc[0, "power_rating_v4"] = 2.0
    recent = tournament_page.simulation_settings(**kwargs, power_ratings=ratings)
    assert tournament_page.simulation_inputs_changed(recent)


def test_store_and_load_simulation_result_is_config_scoped(monkeypatch) -> None:
    state: dict[str, object] = {}
    simulation = _simulation()
    summary = _summary()
    config_path = Path("config/competitions/example.yml")
    settings = tournament_page.simulation_settings(
        config_path=config_path,
        depth_label="Quick",
        random_seed=42,
        config=_config(),
    )
    monkeypatch.setattr(tournament_page.st, "session_state", state)

    tournament_page.store_simulation_result(settings, simulation, summary)

    stored = tournament_page.stored_simulation_result(config_path)
    assert stored is not None
    assert stored[0] is simulation
    assert stored[1] is summary
    assert tournament_page.stored_simulation_result(Path("config/competitions/other.yml")) is None


def test_recorded_winners_apply_to_config_and_can_clear(monkeypatch, tmp_path) -> None:
    state: dict[str, object] = {}
    config_path = tmp_path / "division.yml"
    matchup = MatchupConfig("sf1", "Avon", "Granby")
    monkeypatch.setattr(tournament_page.st, "session_state", state)

    tournament_page.record_matchup_winner(config_path, matchup, "Granby", team_a_score=4, team_b_score=5)
    effective = tournament_page.apply_recorded_winners_to_config(_config(), config_path)

    assert tournament_page.recorded_winners(config_path)["sf1"]["winner"] == "Granby"
    assert effective.bracket_rounds[0].matchups[0].completed_winner == "Granby"

    tournament_page.clear_matchup_winner(config_path, "sf1")
    cleared = tournament_page.apply_recorded_winners_to_config(_config(), config_path)

    assert "sf1" not in tournament_page.recorded_winners(config_path)
    assert cleared.bracket_rounds[0].matchups[0].completed_winner is None


def test_recorded_winners_propagate_through_quarterfinals_and_semifinals(monkeypatch, tmp_path) -> None:
    state: dict[str, object] = {}
    config_path = tmp_path / "eight_team.yml"
    config = tournament_page.build_seeded_competition_config(
        competition_name="Eight Team",
        competition_type="playoffs",
        division_name="U12",
        seeded_teams=[
            ("Seed 1", 1),
            ("Seed 2", 2),
            ("Seed 3", 3),
            ("Seed 4", 4),
            ("Seed 5", 5),
            ("Seed 6", 6),
            ("Seed 7", 7),
            ("Seed 8", 8),
        ],
    )
    monkeypatch.setattr(tournament_page.st, "session_state", state)

    tournament_page.record_matchup_winner(config_path, config.bracket_rounds[0].matchups[0], "Seed 1")
    tournament_page.record_matchup_winner(config_path, config.bracket_rounds[0].matchups[3], "Seed 5")
    resolved = tournament_page.resolved_competition_config(config, config_path, placeholders=True)

    assert resolved.bracket_rounds[1].matchups[0].team_a == "Seed 1"
    assert resolved.bracket_rounds[1].matchups[0].team_b == "Seed 5"
    assert resolved.bracket_rounds[1].matchups[1].team_a == "Winner of prior matchup 2"


def test_recorded_winners_propagate_to_championship_and_champion(monkeypatch, tmp_path) -> None:
    state: dict[str, object] = {}
    config_path = tmp_path / "division.yml"
    config = _config()
    monkeypatch.setattr(tournament_page.st, "session_state", state)

    tournament_page.record_matchup_winner(config_path, config.bracket_rounds[0].matchups[0], "Avon")
    tournament_page.record_matchup_winner(config_path, config.bracket_rounds[0].matchups[1], "Simsbury")
    semifinal_resolved = tournament_page.resolved_competition_config(config, config_path, placeholders=True)

    assert semifinal_resolved.bracket_rounds[1].matchups[0].team_a == "Avon"
    assert semifinal_resolved.bracket_rounds[1].matchups[0].team_b == "Simsbury"

    tournament_page.record_matchup_winner(config_path, semifinal_resolved.bracket_rounds[1].matchups[0], "Simsbury")
    final_resolved = tournament_page.resolved_competition_config(config, config_path, placeholders=True)

    assert final_resolved.bracket_rounds[1].matchups[0].completed_winner == "Simsbury"
    assert tournament_page.competition_champion(final_resolved) == "Simsbury"


def test_first_round_winners_populate_championship_slots_by_matchup_id(monkeypatch, tmp_path) -> None:
    state: dict[str, object] = {}
    config_path = tmp_path / "division.yml"
    config = CompetitionConfig(
        competition_name="Four Team",
        competition_type="playoffs",
        division_name="U12",
        teams=["Avon", "Granby", "RHAM", "Simsbury"],
        seeds={"Avon": 1, "Granby": 4, "RHAM": 2, "Simsbury": 3},
        bracket_rounds=[
            BracketRoundConfig(
                "Semifinals",
                [
                    MatchupConfig("r1_m1", "Avon", "Granby"),
                    MatchupConfig("r1_m2", "RHAM", "Simsbury"),
                ],
            ),
            BracketRoundConfig("Championship", [MatchupConfig("r2_m1", "Winner of r1_m1", "Winner of r1_m2")]),
        ],
    )
    monkeypatch.setattr(tournament_page.st, "session_state", state)

    tournament_page.record_matchup_winner(config_path, config.bracket_rounds[0].matchups[0], "Avon")
    one_winner = tournament_page.resolved_competition_config(config, config_path, placeholders=True)

    assert one_winner.bracket_rounds[1].matchups[0].team_a == "Avon"
    assert one_winner.bracket_rounds[1].matchups[0].team_b == "Winner of prior matchup 2"

    tournament_page.record_matchup_winner(config_path, config.bracket_rounds[0].matchups[1], "RHAM")
    both_winners = tournament_page.resolved_competition_config(config, config_path, placeholders=True)

    assert both_winners.bracket_rounds[1].matchups[0].team_a == "Avon"
    assert both_winners.bracket_rounds[1].matchups[0].team_b == "RHAM"


def test_clearing_prior_winner_reverts_dependent_slot(monkeypatch, tmp_path) -> None:
    state: dict[str, object] = {}
    config_path = tmp_path / "division.yml"
    config = CompetitionConfig(
        competition_name="Four Team",
        competition_type="playoffs",
        division_name="U12",
        teams=["Avon", "Granby", "RHAM", "Simsbury"],
        seeds={},
        bracket_rounds=[
            BracketRoundConfig("Semifinals", [MatchupConfig("r1_m1", "Avon", "Granby"), MatchupConfig("r1_m2", "RHAM", "Simsbury")]),
            BracketRoundConfig("Championship", [MatchupConfig("r2_m1", "Winner of r1_m1", "Winner of r1_m2")]),
        ],
    )
    monkeypatch.setattr(tournament_page.st, "session_state", state)

    tournament_page.record_matchup_winner(config_path, config.bracket_rounds[0].matchups[0], "Avon")
    tournament_page.clear_matchup_winner(config_path, "r1_m1")
    resolved = tournament_page.resolved_competition_config(config, config_path, placeholders=True)

    assert resolved.bracket_rounds[1].matchups[0].team_a == "Winner of prior matchup 1"


def test_resolver_handles_display_only_prior_matchup_fallback(monkeypatch, tmp_path) -> None:
    state: dict[str, object] = {}
    config_path = tmp_path / "division.yml"
    config = CompetitionConfig(
        competition_name="Display Only",
        competition_type="playoffs",
        division_name="U12",
        teams=["Avon", "Granby", "RHAM", "Simsbury"],
        seeds={},
        bracket_rounds=[
            BracketRoundConfig("Semifinals", [MatchupConfig("sf1", "Avon", "Granby"), MatchupConfig("sf2", "RHAM", "Simsbury")]),
            BracketRoundConfig("Championship", [MatchupConfig("final", "Winner of prior matchup 1", "Winner of prior matchup 2")]),
        ],
    )
    monkeypatch.setattr(tournament_page.st, "session_state", state)

    tournament_page.record_matchup_winner(config_path, config.bracket_rounds[0].matchups[0], "Avon")
    resolved = tournament_page.resolved_competition_config(config, config_path, placeholders=True)

    assert resolved.bracket_rounds[1].matchups[0].team_a == "Avon"
    assert resolved.bracket_rounds[1].matchups[0].team_b == "Winner of prior matchup 2"


def test_partial_bracket_uses_placeholders_for_waiting_matchups(monkeypatch, tmp_path) -> None:
    state: dict[str, object] = {}
    config_path = tmp_path / "division.yml"
    config = CompetitionConfig(
        competition_name="Partial",
        competition_type="playoffs",
        division_name="U12",
        teams=["Avon", "Granby", "RHAM", "Simsbury"],
        seeds={"Avon": 1, "Granby": 4, "RHAM": 2, "Simsbury": 3},
        bracket_rounds=[
            BracketRoundConfig(
                "Semifinals",
                [
                    MatchupConfig("sf1", "Avon", "Granby"),
                    MatchupConfig("sf2", "RHAM", "Simsbury"),
                ],
            ),
            BracketRoundConfig("Championship", [MatchupConfig("final", "Avon", "RHAM")]),
        ],
    )
    monkeypatch.setattr(tournament_page.st, "session_state", state)

    tournament_page.record_matchup_winner(config_path, config.bracket_rounds[0].matchups[0], "Avon")
    resolved = tournament_page.resolved_competition_config(config, config_path, placeholders=True)

    assert resolved.bracket_rounds[1].matchups[0].team_a == "Avon"
    assert resolved.bracket_rounds[1].matchups[0].team_b == "Winner of prior matchup 2"
    assert tournament_page.is_playable_matchup(
        resolved.bracket_rounds[1].matchups[0].team_a,
        resolved.bracket_rounds[1].matchups[0].team_b,
    ) is False


def test_record_matchup_winner_rejects_invalid_winner(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(tournament_page.st, "session_state", {})

    try:
        tournament_page.record_matchup_winner(tmp_path / "division.yml", MatchupConfig("m1", "Avon", "Granby"), "RHAM")
    except ValueError as exc:
        assert "Winner must be one of the two matchup teams" in str(exc)
    else:
        raise AssertionError("Expected invalid winner to be rejected")


def test_matchup_simulation_row_falls_back_for_missing_simulation() -> None:
    row = tournament_page.matchup_simulation_row(pd.DataFrame(), "Semifinals", MatchupConfig("m1", "Avon", "Granby"))

    assert row["team_a"] == "Avon"
    assert row["team_b"] == "Granby"
    assert row["team_a_win_probability"] == 0.5
    assert "Run the simulation" in row["note"]


def test_matchup_simulation_row_handles_waiting_placeholder() -> None:
    row = tournament_page.matchup_simulation_row(
        _simulation(),
        "Final",
        MatchupConfig("final", "Avon", "Winner of prior matchup 2"),
    )

    assert row["team_b"] == "Winner of prior matchup 2"
    assert "Waiting on an earlier result" in row["note"]


def test_old_matchup_odds_are_not_relabelled_after_an_upset() -> None:
    row = tournament_page.matchup_simulation_row(
        _simulation(), "Final", MatchupConfig("final", "Granby", "Simsbury"),
    )
    assert row["team_a"] == "Granby"
    assert row["team_a_win_probability"] == 0.5
    assert "Run the simulation" in row["note"]


def test_recorded_final_is_invalidated_when_its_opponent_changes(monkeypatch, tmp_path) -> None:
    config = _config()
    path = tmp_path / "changed.yml"
    monkeypatch.setattr(tournament_page.st, "session_state", {})
    first = config.bracket_rounds[0].matchups[0]
    tournament_page.record_matchup_winner(path, first, "Avon")
    resolved = tournament_page.resolved_competition_config(config, path, placeholders=True)
    final = resolved.bracket_rounds[1].matchups[0]
    tournament_page.record_matchup_winner(path, final, "Simsbury")
    assert tournament_page.resolved_competition_config(config, path, placeholders=True).bracket_rounds[1].matchups[0].completed_winner == "Simsbury"
    tournament_page.record_matchup_winner(path, first, "Granby")
    changed = tournament_page.resolved_competition_config(config, path, placeholders=False)
    final = changed.bracket_rounds[1].matchups[0]
    assert final.team_a == "Granby"
    assert final.team_b == "Simsbury"
    assert final.completed_winner is None
    assert tournament_page.effective_completed_winner(path, final) is None
    tournament_page.competition.validate_competition_config(changed)


def test_bye_slots_resolve_only_their_explicit_feeders(monkeypatch, tmp_path) -> None:
    config = tournament_page.build_seeded_competition_config(
        competition_name="Three Team", competition_type="tournament", division_name="U12",
        seeded_teams=[("Seed 1", 1), ("Seed 2", 2), ("Seed 3", 3)],
    )
    path = tmp_path / "bye.yml"
    monkeypatch.setattr(tournament_page.st, "session_state", {})
    resolved = tournament_page.resolved_competition_config(config, path, placeholders=True)
    final = resolved.bracket_rounds[1].matchups[0]
    assert final.team_a == "Seed 1"
    assert final.team_b == "Winner of prior matchup 1"
    tournament_page.record_matchup_winner(path, config.bracket_rounds[0].matchups[0], "Seed 3")
    resolved = tournament_page.resolved_competition_config(config, path, placeholders=False)
    final = resolved.bracket_rounds[1].matchups[0]
    assert (final.team_a, final.team_b) == ("Seed 1", "Seed 3")
    tournament_page.competition.validate_competition_config(resolved)


def test_tournament_matchup_preview_data_uses_existing_dashboard_helpers(monkeypatch) -> None:
    class Prediction:
        projected_team_a_goals = 4.8
        projected_team_b_goals = 5.2

    def fake_prediction(team_a, team_b, ratings, team_games, sos, power_ratings):
        del team_a, team_b, ratings, team_games, sos, power_ratings
        return Prediction()

    def fake_context(team_a, team_b, power_ratings):
        del power_ratings
        return {
            "predicted_winner": team_b,
            "team_a_probability": 0.44,
            "team_b_probability": 0.56,
        }

    def fake_preview(team_a, team_b, prediction, power_context, power_ratings, trends, sos):
        del prediction, power_context, power_ratings, trends, sos
        return {
            "favorite": team_b,
            "team_a_probability": "44.0%",
            "team_b_probability": "56.0%",
            "team_a_score": "4.8",
            "team_b_score": "5.2",
            "edge_label": "Slight Edge",
            "fan_outlook": "Competitive Matchup",
            "game_style": "Tight Contest",
            "observations": [f"{team_b} has a narrow edge."],
            "keys": ["Can the underdog keep it close?"],
        }

    monkeypatch.setattr(tournament_page.dashboard, "build_matchup_prediction", fake_prediction)
    monkeypatch.setattr(tournament_page.dashboard, "matchup_power_context", fake_context)
    monkeypatch.setattr(tournament_page.dashboard, "game_preview_data", fake_preview)

    data = {
        "ratings": pd.DataFrame([{"team": "Avon"}, {"team": "Granby"}]),
        "team_games": pd.DataFrame([{"team": "Avon"}, {"team": "Granby"}]),
        "power_ratings": pd.DataFrame([{"team": "Avon"}, {"team": "Granby"}]),
        "sos": pd.DataFrame(),
        "trends": pd.DataFrame(),
    }

    preview = tournament_page.tournament_matchup_preview_data("Avon", "Granby", data)

    assert preview["favorite"] == "Granby"
    assert preview["team_a_probability"] == 0.44
    assert preview["team_b_probability"] == 0.56
    assert preview["interpretation_label"] == "Competitive Matchup"
    assert preview["game_style"] == "Tight Contest"


def test_short_format_preview_matches_simulation_probability(monkeypatch) -> None:
    from dataclasses import replace

    ratings = pd.DataFrame([
        {"team": "Avon", "power_rating_v4": 3.0},
        {"team": "Granby", "power_rating_v4": -1.0},
    ])
    monkeypatch.setattr(tournament_page.dashboard, "build_matchup_prediction", lambda *args: object())
    monkeypatch.setattr(tournament_page.dashboard, "game_preview_data", lambda *args: {
        "favorite": args[3]["predicted_winner"], "team_a_score": "6.0", "team_b_score": "3.0",
        "game_style": "Competitive", "observations": [], "keys": [],
    })
    data = {"power_ratings": ratings, "ratings": ratings, "team_games": ratings}
    config = replace(_config(), scoring_environment_multiplier=0.75)
    preview = tournament_page.tournament_matchup_preview_data(
        "Avon", "Granby", data, scoring_environment_multiplier=0.75,
    )
    assert preview["team_a_probability"] == tournament_page.matchup_win_probability(
        config, "Avon", "Granby", ratings,
    )
    assert preview["team_a_probability"] < tournament_page.dashboard.matchup_power_context(
        "Avon", "Granby", ratings,
    )["team_a_probability"]


def test_should_run_simulation_requires_explicit_click_and_valid_config() -> None:
    assert tournament_page.should_run_simulation(False) is False
    assert tournament_page.should_run_simulation(True) is True
    assert tournament_page.should_run_simulation(True, "Select at least two teams.") is False


def test_validate_simulation_ready_blocks_incomplete_configs() -> None:
    valid = _config()
    ratings = pd.DataFrame([{"team": "Avon", "power_rating_v3_recency": 1.0}])
    empty_bracket = CompetitionConfig(
        competition_name="Incomplete",
        competition_type="playoffs",
        division_name="Division A",
        teams=["Avon", "Granby"],
        seeds={"Avon": 1, "Granby": 2},
        bracket_rounds=[],
    )

    tournament_page.validate_simulation_ready(valid, ratings)
    try:
        tournament_page.validate_simulation_ready(empty_bracket, ratings)
    except ValueError as exc:
        assert "bracket rounds" in str(exc)
    else:
        raise AssertionError("Expected invalid bracket to be blocked")


def test_main_renders_basic_shell_when_no_configs(monkeypatch, tmp_path) -> None:
    calls: list[tuple[str, str]] = []

    monkeypatch.setattr(tournament_page, "COMPETITIONS_DIR", tmp_path)
    monkeypatch.setattr(tournament_page.dashboard, "render_data_freshness", lambda: calls.append(("freshness", "")))
    monkeypatch.setattr(tournament_page.st, "title", lambda text: calls.append(("title", text)))
    monkeypatch.setattr(tournament_page.st, "caption", lambda text: calls.append(("caption", text)))
    monkeypatch.setattr(tournament_page.st, "divider", lambda: calls.append(("divider", "")))
    monkeypatch.setattr(tournament_page, "render_no_configs_message", lambda: calls.append(("fallback", "")))
    monkeypatch.setattr(tournament_page.dashboard, "load_dashboard_data", lambda: {"power_ratings": pd.DataFrame()})
    monkeypatch.setattr(tournament_page, "render_competition_builder", lambda data, configs: calls.append(("builder", "")))

    tournament_page.main()

    assert ("title", "Tournament Simulator") in calls
    assert any(kind == "caption" and "Competition config status" in text for kind, text in calls)
    assert ("builder", "") in calls
    assert ("fallback", "") in calls


def test_competition_overview_helpers() -> None:
    config = _config()
    seeds = tournament_page.seed_table(config)

    assert tournament_page.persisted_winner_count(config) == 1
    assert seeds["team"].tolist() == ["Avon", "RHAM", "Simsbury", "Granby"]


def test_tournament_outlook_cards_include_core_storylines() -> None:
    cards = tournament_page.tournament_outlook_cards(_config(), _simulation(), _summary())
    labels = {card["label"] for card in cards}

    assert "Title Favorite" in labels
    assert "Most Likely Finalists" in labels
    assert "Upset Watch" in labels
    assert "Tightest Matchup" in labels
    assert cards == tournament_page.tournament_outlook_cards(_config(), _simulation(), _summary())


def test_matchup_selectors_identify_risk_favorite_and_tight_match() -> None:
    simulation = _simulation()

    assert tournament_page.highest_upset_risk_matchup(simulation)["matchup_id"] == "final"
    assert tournament_page.strongest_favorite_matchup(simulation)["matchup_id"] == "sf1"
    assert tournament_page.tightest_projected_matchup(simulation)["matchup_id"] == "final"


def test_first_unresolved_round_skips_completed_rounds_when_needed() -> None:
    config = CompetitionConfig(
        competition_name="Completed Semis",
        competition_type="playoffs",
        division_name="Division A",
        teams=["Avon", "Granby", "RHAM", "Simsbury"],
        seeds={},
        bracket_rounds=[
            BracketRoundConfig(
                "Semifinals",
                [
                    MatchupConfig("sf1", "Avon", "Granby", completed_winner="Avon"),
                    MatchupConfig("sf2", "RHAM", "Simsbury", completed_winner="RHAM"),
                ],
            ),
            BracketRoundConfig("Final", [MatchupConfig("final", "Avon", "RHAM")]),
        ],
    )

    assert tournament_page.first_unresolved_round(config).name == "Final"


def test_parse_round_advancement_and_charts_compile() -> None:
    parsed = tournament_page.parse_round_advancement("Semifinals: 78.0%; Final: 62.0%")

    assert parsed == {"Semifinals": 0.78, "Final": 0.62}
    assert isinstance(tournament_page.championship_probability_chart(_summary()), alt.Chart)
    assert isinstance(tournament_page.advancement_probability_chart(_summary()), alt.Chart)


def test_matchup_outlook_sentence_handles_completed_and_upset_watch() -> None:
    completed = _simulation().iloc[1]
    upset = _simulation().iloc[2]

    assert "already recorded" in tournament_page.matchup_outlook_sentence(completed, 0.54, False)
    assert "lower-seed push" in tournament_page.matchup_outlook_sentence(upset, 0.62, True)


def test_story_badge_falls_back_when_dashboard_helper_missing(monkeypatch) -> None:
    monkeypatch.delattr(tournament_page.dashboard, "story_badge", raising=False)

    first = tournament_page.story_badge("Upset Watch")
    second = tournament_page.story_badge("Upset Watch")

    assert first == second
    assert "Upset Watch" in first
    assert "#fef3c7" in first


def test_edge_helpers_fall_back_when_dashboard_helpers_missing(monkeypatch) -> None:
    monkeypatch.delattr(tournament_page.dashboard, "prediction_edge_label", raising=False)
    monkeypatch.delattr(tournament_page.dashboard, "edge_badge", raising=False)

    label = tournament_page.prediction_edge_label(0.72)
    badge = tournament_page.edge_badge(label)

    assert label == "Solid Favorite"
    assert "Solid Favorite" in badge


def test_matchup_preview_card_renders_without_shared_badge_helpers(monkeypatch) -> None:
    calls: list[tuple[str, object]] = []

    class FakeColumn:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def metric(self, label, value):
            calls.append((str(label), value))

    class FakeContainer:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

    monkeypatch.delattr(tournament_page.dashboard, "story_badge", raising=False)
    monkeypatch.delattr(tournament_page.dashboard, "edge_badge", raising=False)
    monkeypatch.delattr(tournament_page.dashboard, "prediction_edge_label", raising=False)
    monkeypatch.setattr(tournament_page.st, "container", lambda **kwargs: FakeContainer())
    monkeypatch.setattr(tournament_page.st, "markdown", lambda *args, **kwargs: calls.append(("markdown", args[0])))
    monkeypatch.setattr(tournament_page.st, "caption", lambda text: calls.append(("caption", text)))
    monkeypatch.setattr(tournament_page.st, "warning", lambda text: calls.append(("warning", text)))
    monkeypatch.setattr(
        tournament_page.st,
        "columns",
        lambda count: [FakeColumn() for _ in range(len(count) if isinstance(count, (list, tuple)) else count)],
    )

    tournament_page.render_matchup_preview_card(_simulation().iloc[0])

    assert ("Favorite", "Avon") in calls
    assert any(kind == "markdown" and "Heavy Favorite" in str(value) for kind, value in calls)


def test_most_likely_path_story_and_toughest_path_are_deterministic() -> None:
    first = tournament_page.most_likely_path_story(_config(), _simulation(), _summary())
    second = tournament_page.most_likely_path_story(_config(), _simulation(), _summary())
    tough = tournament_page.toughest_projected_path_card(_config(), _simulation(), _summary())

    assert first == second
    assert "Avon" in first
    assert tough is not None
    assert tough["label"] == "Toughest Projected Path"


def test_roadblock_cards_include_upset_and_lower_seed() -> None:
    cards = tournament_page.roadblock_cards(_config(), _simulation(), _summary())
    labels = {card["label"] for card in cards}

    assert "Potential Upset Zone" in labels
    assert "Most Dangerous Lower Seed" in labels


def test_championship_favorite_cards_include_compact_bar_data() -> None:
    cards = tournament_page.championship_favorite_cards(_summary())

    assert cards[0]["team"] == "Avon"
    assert cards[0]["championship_probability"] == "58.0%"
    assert cards[0]["deep_run_probability"] == "78.0%"
    assert cards[0]["bar_width"] == "58%"
    summary = _summary().assign(finalist_probability=[0.65, 0.25, 0.1])
    assert tournament_page.championship_favorite_cards(summary)[0]["deep_run_probability"] == "65.0%"


def test_bracket_team_line_highlights_favorite_and_probabilities() -> None:
    line = tournament_page.bracket_team_line("Avon", _config(), _summary(), True, 0.78)

    assert "#1 Avon" in line
    assert "Win Probability 78%" in line
    assert "Title 58%" in line
    assert "#f0fdf4" in line


def test_result_bracket_team_line_switches_to_result_mode() -> None:
    winner = tournament_page.result_bracket_team_line("Avon", _config(), "Avon", "Final: Avon 6, Granby 2")
    loser = tournament_page.result_bracket_team_line("Granby", _config(), "Avon", "Final: Avon 6, Granby 2")

    assert "Advanced" in winner
    assert "Eliminated" in loser
    assert "Matchup" not in winner
    assert "#f0fdf4" in winner
    assert "opacity:0.72" in loser


def test_completed_matchup_badge_logic_is_contextual() -> None:
    favorite_row = _simulation().iloc[0]
    upset_row = favorite_row.copy()
    upset_row["expected_winner"] = "Avon"

    assert tournament_page.completed_matchup_badge(favorite_row, "Avon", 4) == "Favorite Advanced"
    assert tournament_page.completed_matchup_badge(favorite_row, "Avon", 6) == "Statement Win"
    assert tournament_page.completed_matchup_badge(favorite_row, "Avon", 1) == "Narrow Escape"
    assert tournament_page.completed_matchup_badge(upset_row, "Granby", 2) == "Upset Complete"
    upset_row["expected_winner"] = "Granby"
    assert tournament_page.completed_matchup_badge(upset_row, "Granby", 2) == "Upset Complete"


def test_road_matchup_badge_avoids_upset_watch_for_unresolved_championship() -> None:
    row = pd.Series(
        {
            "round": "Championship",
            "team_a": "Winner of prior matchup 1",
            "team_b": "Winner of prior matchup 2",
            "team_a_win_probability": 0.5,
            "upset_likelihood": 0.5,
        }
    )

    assert tournament_page.road_matchup_badge(row) == "Awaiting Semifinal Winners"


def test_road_matchup_badge_avoids_upset_watch_for_strong_favorite() -> None:
    row = pd.Series(
        {
            "round": "Quarterfinals",
            "team_a": "Granby",
            "team_b": "West Hartford Green",
            "team_a_win_probability": 0.18,
            "upset_likelihood": 0.45,
        }
    )

    assert tournament_page.road_matchup_badge(row) == "Heavy Favorite"


def test_road_matchup_badge_allows_upset_watch_for_vulnerable_favorite() -> None:
    row = pd.Series(
        {
            "round": "Quarterfinals",
            "team_a": "Avon",
            "team_b": "RHAM",
            "team_a_win_probability": 0.57,
            "upset_likelihood": 0.43,
        }
    )

    assert tournament_page.road_matchup_badge(row) == "Upset Watch"


def test_road_matchup_badge_aligns_with_preview_edge_label() -> None:
    strong = pd.Series({"team_a": "A", "team_b": "B", "team_a_win_probability": 0.78, "upset_likelihood": 0.45})
    solid = pd.Series({"team_a": "A", "team_b": "B", "team_a_win_probability": 0.70, "upset_likelihood": 0.45})
    toss_up = pd.Series({"team_a": "A", "team_b": "B", "team_a_win_probability": 0.53, "upset_likelihood": 0.47})

    assert tournament_page.matchup_interpretation_label(tournament_page.favorite_probability(strong)) == "Heavy Favorite"
    assert tournament_page.road_matchup_badge(strong) == "Heavy Favorite"
    assert tournament_page.matchup_interpretation_label(tournament_page.favorite_probability(solid)) == "Strong Edge"
    assert tournament_page.road_matchup_badge(solid) == "Strong Edge"
    assert tournament_page.matchup_interpretation_label(tournament_page.favorite_probability(toss_up)) == "Toss-Up"
    assert tournament_page.road_matchup_badge(toss_up) == "Toss-Up"


def test_compact_preview_uses_single_interpretation_label_and_win_probability(monkeypatch) -> None:
    calls: list[tuple[str, object]] = []

    class FakeExpander:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

    class FakeColumn:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def metric(self, label, value):
            calls.append(("metric", label))

    monkeypatch.setattr(tournament_page.st, "expander", lambda *args, **kwargs: FakeExpander())
    monkeypatch.setattr(tournament_page.st, "info", lambda text: calls.append(("info", text)))
    monkeypatch.setattr(tournament_page.st, "markdown", lambda text, **kwargs: calls.append(("markdown", text)))
    monkeypatch.setattr(
        tournament_page.st,
        "columns",
        lambda count: [FakeColumn() for _ in range(len(count) if isinstance(count, (list, tuple)) else count)],
    )
    monkeypatch.setattr(tournament_page.st, "caption", lambda text: calls.append(("caption", text)))
    monkeypatch.setattr(
        tournament_page,
        "tournament_matchup_preview_data",
        lambda team_a, team_b, data: {
            "favorite": team_a,
            "team_a_probability": 0.64,
            "team_b_probability": 0.36,
            "team_a_score": "6.1",
            "team_b_score": "4.8",
            "interpretation_label": "Slight Edge",
            "observations": ["One clear note."],
            "keys": ["One key."],
        },
    )

    tournament_page.render_compact_matchup_preview(
        pd.Series({"team_a": "West Hartford Green", "team_b": "Colchester"}),
        {},
    )

    markdown = " ".join(str(value) for kind, value in calls if kind == "markdown")
    assert "Slight Edge" in markdown
    assert "Competitive Matchup" not in markdown
    assert "Playoff Edge" not in markdown
    rendered_text = " ".join(str(value) for _, value in calls)
    assert "Win Probability" in rendered_text
    assert "Projected goals" in rendered_text


def test_recorded_score_helpers_return_score_and_margin(monkeypatch, tmp_path) -> None:
    state: dict[str, object] = {}
    config_path = tmp_path / "division.yml"
    matchup = MatchupConfig("sf1", "Avon 12U", "Granby 12U")
    monkeypatch.setattr(tournament_page.st, "session_state", state)

    tournament_page.record_matchup_winner(config_path, matchup, "Avon 12U", team_a_score=6, team_b_score=4)

    assert tournament_page.recorded_score_text(config_path, matchup) == "Final: Avon 12U 6, Granby 12U 4"
    assert tournament_page.recorded_score_margin(config_path, matchup) == 2


def test_road_matchup_card_includes_preview_and_completed_result_mode(monkeypatch, tmp_path) -> None:
    calls: list[tuple[str, object]] = []

    class FakeContainer:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

    monkeypatch.setattr(tournament_page.st, "container", lambda **kwargs: FakeContainer())
    monkeypatch.setattr(tournament_page.st, "markdown", lambda text, **kwargs: calls.append(("markdown", text)))
    monkeypatch.setattr(tournament_page.st, "caption", lambda text: calls.append(("caption", text)))
    monkeypatch.setattr(tournament_page.st, "success", lambda text: calls.append(("success", text)))
    monkeypatch.setattr(tournament_page, "render_compact_matchup_preview", lambda matchup, data: calls.append(("preview", matchup["matchup_id"])))
    monkeypatch.setattr(tournament_page, "render_record_result_controls", lambda matchup, config_path, completed_winner: completed_winner)

    tournament_page.render_bracket_matchup_card(
        _simulation().iloc[1],
        _config(),
        _summary(),
        _config().bracket_rounds[0].matchups[1],
        tmp_path / "division.yml",
        {"ratings": pd.DataFrame()},
    )

    assert ("preview", "sf2") in calls
    assert any(kind == "markdown" and "Eliminated" in str(value) for kind, value in calls)
    assert any(kind == "success" and "Winner recorded: Simsbury" in str(value) for kind, value in calls)


def test_current_round_summary_does_not_render_duplicate_result_controls(monkeypatch, tmp_path) -> None:
    calls: list[tuple[str, object]] = []

    class FakeColumn:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

    monkeypatch.setattr(tournament_page.st, "subheader", lambda text: calls.append(("subheader", text)))
    monkeypatch.setattr(tournament_page.st, "caption", lambda text: calls.append(("caption", text)))
    monkeypatch.setattr(
        tournament_page.st,
        "columns",
        lambda count: [FakeColumn() for _ in range(len(count) if isinstance(count, (list, tuple)) else count)],
    )
    monkeypatch.setattr(tournament_page, "render_matchup_preview_card", lambda *args, **kwargs: calls.append(("card_args", len(args))))
    monkeypatch.setattr(
        tournament_page,
        "render_record_result_controls",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("duplicate controls rendered")),
    )

    tournament_page.render_current_round_matchups(_config(), _simulation(), tmp_path / "division.yml", {})

    assert ("subheader", "Current Round Summary") in calls
    assert all(value == 1 for kind, value in calls if kind == "card_args")


def test_current_round_summary_handles_completed_bracket_without_bottom_crash(monkeypatch, tmp_path) -> None:
    calls: list[tuple[str, object]] = []
    complete = CompetitionConfig(
        competition_name="Complete",
        competition_type="playoffs",
        division_name="U12",
        teams=["Avon", "Granby"],
        seeds={"Avon": 1, "Granby": 2},
        bracket_rounds=[
            BracketRoundConfig("Championship", [MatchupConfig("final", "Avon", "Granby", completed_winner="Avon")])
        ],
    )

    monkeypatch.setattr(tournament_page.st, "subheader", lambda text: calls.append(("subheader", text)))
    monkeypatch.setattr(tournament_page.st, "success", lambda text: calls.append(("success", text)))

    tournament_page.render_current_round_matchups(complete, pd.DataFrame(), tmp_path / "division.yml", {})

    assert ("success", "Bracket complete. Champion: Avon") in calls


def test_highest_round_advancement_probability_parses_rounds() -> None:
    assert tournament_page.highest_round_advancement_probability("Semifinals: 78.0%; Final: 62.0%") == 0.78
    assert tournament_page.highest_round_advancement_probability("") == 0.0


def test_tournament_branding_context_falls_back_when_shared_helpers_missing(monkeypatch) -> None:
    monkeypatch.setattr(tournament_page.dashboard, "matchup_branding_context", None, raising=False)
    monkeypatch.setattr(tournament_page.dashboard, "render_team_branding_header", None, raising=False)
    monkeypatch.setattr(tournament_page.dashboard, "load_club_branding_registry", None, raising=False)

    registry = tournament_page.load_tournament_branding_registry()
    context = tournament_page.tournament_matchup_branding_context(
        "Glastonbury 12U Blue",
        "RHAM 12U",
        registry,
    )

    assert context["Glastonbury 12U Blue"]["club_name"] == "Glastonbury Lacrosse Club"
    assert context["Glastonbury 12U Blue"]["branding_applied"] is True

    class FakeContainer:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

    monkeypatch.setattr(tournament_page.st, "container", lambda *args, **kwargs: FakeContainer())
    monkeypatch.setattr(tournament_page.st, "columns", lambda spec: [FakeContainer() for _ in range(len(spec))])
    monkeypatch.setattr(tournament_page.st, "image", lambda *args, **kwargs: None)
    monkeypatch.setattr(tournament_page.st, "markdown", lambda *args, **kwargs: None)
    monkeypatch.setattr(tournament_page.st, "caption", lambda *args, **kwargs: None)

    tournament_page.render_tournament_branding_header(
        "Glastonbury 12U Blue",
        context["Glastonbury 12U Blue"],
        favored=True,
        compact=True,
    )


def test_render_compact_bracket_team_row_handles_missing_branding(monkeypatch) -> None:
    class FakeContainer:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

    monkeypatch.setattr(tournament_page.st, "container", lambda *args, **kwargs: FakeContainer())
    monkeypatch.setattr(tournament_page.st, "columns", lambda spec: [FakeContainer() for _ in range(len(spec))])
    monkeypatch.setattr(tournament_page.st, "image", lambda *args, **kwargs: None)
    monkeypatch.setattr(tournament_page.st, "markdown", lambda *args, **kwargs: None)
    monkeypatch.setattr(tournament_page.st, "caption", lambda *args, **kwargs: None)

    tournament_page.render_compact_bracket_team_row(
        "Unbranded Team",
        {
            "logo_path": "",
            "primary_color": "",
            "secondary_color": "",
        },
        "1 Unbranded Team",
        "Win Probability 50% | Title 10%",
    )


def test_serving_switches_match_frozen_shadow_and_invalidate_tournament(monkeypatch, tmp_path):
    import pytest
    from dataclasses import replace
    from cvyl_scraper import model_policy
    from cvyl_scraper.elo import build_elo_outputs
    from cvyl_scraper.modeling import build_team_games
    from cvyl_scraper.power_v4_opponent_adjusted import build_power_ratings_v4_opponent_adjusted
    from cvyl_scraper.shadow_monitor import build_scheduled_forecasts

    fixtures = [
        ("a", "2027-04-01", "Avon", "Granby", 8, 2),
        ("b", "2027-04-02", "Avon", "RHAM", 6, 4),
        ("c", "2027-04-03", "Granby", "RHAM", 3, 5),
        ("d", "2027-04-06", "Avon", "Granby", None, None),
        ("e", "2027-04-06", "Avon", "Simsbury", None, None),
    ]
    games = pd.DataFrame([
        dict(game_id=gid, game_date=date, game_time=None, season=2027, division="U12 Boys",
             home_team=home, away_team=away, home_score=hs, away_score=aws,
             status="scheduled" if hs is None else "completed")
        for gid, date, home, away, hs, aws in fixtures
    ])
    team_games = build_team_games(games)
    ratings, _ = build_elo_outputs(team_games)
    power = build_power_ratings_v4_opponent_adjusted(team_games)
    data = dict(ratings=ratings, team_games=team_games, power_ratings=power)
    shadow = build_scheduled_forecasts(games, None, as_of="2027-04-05").set_index("game_id")
    policy_file = tmp_path / "model_policy.yml"
    monkeypatch.setattr(model_policy, "DEFAULT_MODEL_POLICY_PATH", policy_file)
    config = _config()
    kwargs = dict(config_path=Path("example.yml"), depth_label="Quick", random_seed=42,
                  config=config, power_ratings=power)

    def select(prob, score):
        policy_file.write_text(f"probability_model: {prob}\nscore_model: {score}\n")

    def matchup():
        return tournament_page.dashboard.build_matchup_prediction(
            "Avon", "Granby", ratings, team_games, pd.DataFrame(), power
        )

    select("power_v4", "current_formula")
    baseline = matchup()
    old_settings = tournament_page.simulation_settings(**kwargs)
    monkeypatch.setattr(tournament_page.st, "session_state", {tournament_page.SIMULATION_SETTINGS_KEY: old_settings})
    assert baseline.current_power_probability_team_a == pytest.approx(shadow.loc["d", "power_v4_serving_probability"])
    assert baseline.projected_team_a_goals == pytest.approx(shadow.loc["d", "current_score_home"])

    select("adaptive_v5", "current_formula")
    v5 = matchup()
    assert v5.current_power_probability_team_a == pytest.approx(shadow.loc["d", "adaptive_v5_home_probability"])
    assert v5.current_power_probability_team_a != baseline.current_power_probability_team_a
    assert v5.projected_team_a_goals == baseline.projected_team_a_goals
    assert tournament_page.simulation_inputs_changed(tournament_page.simulation_settings(**kwargs))
    assert tournament_page.dashboard.matchup_power_context("Avon", "Simsbury", power)["team_a_probability"] == pytest.approx(
        shadow.loc["e", "adaptive_v5_home_probability"]
    )
    assert model_policy.serving_power_probability("Simsbury", "Avon", power) == pytest.approx(
        1 - shadow.loc["e", "adaptive_v5_home_probability"]
    )

    for multiplier in (1.0, 0.75):
        variant = replace(config, scoring_environment_multiplier=multiplier)
        simulation, summary = tournament_page.build_competition_simulation(variant, power, simulations=100)
        preview = tournament_page.tournament_matchup_preview_data(
            "Avon", "Granby", data, scoring_environment_multiplier=multiplier
        )
        assert "unavailable" not in preview, preview
        assert preview["team_a_probability"] == pytest.approx(simulation.iloc[0]["team_a_win_probability"])
        assert summary["championship_probability"].sum() == pytest.approx(1.0)

    select("adaptive_v5", "ridge_light_margin_current_total")
    both = matchup()
    assert both.current_power_probability_team_a == v5.current_power_probability_team_a
    assert both.projected_team_a_goals == pytest.approx(shadow.loc["d", "score_challenger_home"])
    assert both.projected_team_b_goals == pytest.approx(shadow.loc["d", "score_challenger_away"])
    assert both.projected_total_goals == pytest.approx(baseline.projected_total_goals)
    assert both.projected_margin != baseline.projected_margin
    preview = tournament_page.tournament_matchup_preview_data("Avon", "Granby", data)
    assert preview["team_a_score"] == f"{both.projected_team_a_goals:.1f}"
    assert preview["team_b_score"] == f"{both.projected_team_b_goals:.1f}"
    pd.testing.assert_frame_equal(build_scheduled_forecasts(games, None, as_of="2027-04-05").set_index("game_id"), shadow)

    select("power_v4", "ridge_light_margin_current_total")
    score_only = matchup()
    assert score_only.current_power_probability_team_a == baseline.current_power_probability_team_a
    assert score_only.projected_margin == both.projected_margin
    select("power_v4", "current_formula")
    assert matchup() == baseline


def test_age_group_competition_files_and_state_are_independent(monkeypatch, tmp_path):
    page = tournament_page
    dashboard = page.dashboard
    state = {}
    monkeypatch.setattr(page.st, "session_state", state)
    monkeypatch.setattr(page, "COMPETITIONS_DIR", tmp_path)
    config = _config()
    matchup = config.bracket_rounds[0].matchups[0]
    simulation, summary = _simulation(), _summary()
    paths = {}
    keys = {}

    for group in ("u12", "u14"):
        state[dashboard.AGE_GROUP_KEY] = group
        path = page.competition_config_path("same_name.yml")
        paths[group] = path
        keys[group] = (
            page.builder_field_key(config, "division_name"),
            page.builder_seed_key(config, "Avon"),
            page.matchup_widget_key("winner", path, matchup.matchup_id),
        )
        assert page.stored_simulation_result(path) is None
        assert not page.recorded_winners(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(group)
        page.store_simulation_result({"config_path": str(path)}, simulation, summary)
        page.record_matchup_winner(path, matchup, matchup.team_a if group == "u12" else matchup.team_b)

    assert paths["u12"] != paths["u14"]
    assert paths["u12"].read_text() == "u12"
    assert paths["u14"].read_text() == "u14"
    assert set(keys["u12"]).isdisjoint(keys["u14"])
    for group, winner in [("u12", matchup.team_a), ("u14", matchup.team_b)]:
        state[dashboard.AGE_GROUP_KEY] = group
        assert page.available_competition_configs(dashboard.scoped_directory(tmp_path)) == [paths[group]]
        assert page.stored_simulation_result(paths[group]) is not None
        assert page.recorded_matchup_result(paths[group], matchup.matchup_id)["winner"] == winner
        other = "u14" if group == "u12" else "u12"
        assert page.stored_simulation_result(paths[other]) is None
        assert not page.recorded_winners(paths[other])


def test_u14_simulator_rejects_teams_outside_its_rating_roster(monkeypatch):
    import pytest

    page = tournament_page
    monkeypatch.setattr(page.st, "session_state", {page.dashboard.AGE_GROUP_KEY: "u14"})
    with pytest.raises(ValueError, match="not in the selected U14 ratings"):
        page.validate_simulation_ready(_config(), pd.DataFrame({"team": ["Avon 14U", "RHAM 14U"]}))
