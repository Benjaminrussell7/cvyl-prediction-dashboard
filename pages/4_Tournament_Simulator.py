from __future__ import annotations

import html
import re
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1] / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import altair as alt
import pandas as pd
import streamlit as st
import yaml

import cvyl_scraper.competition as competition
from cvyl_scraper.model_policy import rating_and_observed
from cvyl_scraper.power_rating_context import find_power_rating_row
import cvyl_scraper.club_branding as club_branding
from cvyl_scraper.competition import (
    BracketRoundConfig,
    CompetitionConfig,
    MatchupConfig,
    build_competition_simulation,
    load_competition_config,
    matchup_win_probability,
)

import streamlit_app as dashboard


ROOT = Path(__file__).resolve().parents[1]
CLUB_BRANDING_CSV = ROOT / "data" / "processed" / "cvyl_club_branding.csv"
COMPETITIONS_DIR = ROOT / "config" / "competitions"
SIMULATION_DEPTH_OPTIONS = {
    "Quick": 300,
    "Standard recommended": 1000,
    "Deep": 5000,
}
SIMULATION_DEPTH_HELP = (
    "This uses a Monte Carlo simulation, which runs the tournament many times to estimate "
    "advancement and championship chances. Higher depth means more stable results but may "
    "take longer. Standard is a good starting point."
)
RANDOM_SEED_HELP = (
    "The seed makes the simulation repeatable. Using the same seed and settings gives "
    "the same results, which is helpful when comparing scenarios. Most users can leave this alone."
)
SIMULATION_SETTINGS_KEY = "competition_simulation_settings"
SIMULATION_RESULT_KEY = "competition_simulation_result"


def main() -> None:
    st.title("Tournament Simulator")
    st.caption(
        "Preview saved playoff divisions or weekend tournament brackets using the current CVYL Power Rating model."
    )
    dashboard.render_data_freshness()

    st.divider()
    configs = available_competition_configs(dashboard.scoped_directory(COMPETITIONS_DIR))
    st.caption(f"Competition config status: {competition_config_status(configs)}")

    try:
        data = dashboard.load_dashboard_data()
    except Exception as exc:
        st.error(f"Dashboard data could not be loaded: {exc}")
        st.info("Run the data pipeline, then refresh this page.")
        data = {}

    render_competition_builder(data, configs)

    if not configs:
        render_no_configs_message()
        return

    selected = st.selectbox(
        "Competition config",
        configs,
        format_func=lambda path: path.stem.replace("_", " ").title(),
        key=dashboard.scope_key("competition_config"),
    )
    try:
        config = resolved_competition_config(load_competition_config(selected), selected, placeholders=False)
    except ValueError as exc:
        st.error(f"Competition config is invalid: {exc}")
        st.info("Fix the YAML config, then refresh this page to preview the tournament.")
        return
    if data.get("power_ratings", pd.DataFrame()).empty:
        st.warning("Power Rating data is not available yet, so the preview cannot run.")
        return

    render_competition_overview(config)
    result = render_simulation_settings(config, data["power_ratings"], selected)
    if result is None:
        return
    simulation, summary = result
    render_tournament_outlook(config, simulation, summary)
    display_config = resolved_competition_config(config, selected, placeholders=True)
    render_road_to_championship(display_config, simulation, summary, selected, data)
    render_competition_visuals(summary)
    render_current_round_matchups(display_config, simulation, selected, data)


def load_tournament_branding_registry() -> list[club_branding.ClubBranding]:
    shared_loader = getattr(dashboard, "load_club_branding_registry", None)
    if callable(shared_loader):
        try:
            registry = shared_loader()
            if registry:
                return registry
        except Exception:
            pass
    try:
        return club_branding.load_club_branding_registry(csv_path=CLUB_BRANDING_CSV)
    except Exception:
        return []


def tournament_team_branding_context(
    team: str,
    registry: list[club_branding.ClubBranding] | None = None,
) -> dict[str, object]:
    clubs = registry if registry is not None else load_tournament_branding_registry()
    shared_helper = getattr(dashboard, "team_branding_context", None)
    if callable(shared_helper):
        try:
            return shared_helper(team, clubs)
        except Exception:
            pass
    resolution = club_branding.resolve_club_for_team(team, clubs)
    club = resolution.club
    return {
        "team": team,
        "club_name": club.club_name if club is not None else "",
        "logo_url": club.logo_url if club is not None else "",
        "logo_path": club.logo_path if club is not None else "",
        "primary_color": club.primary_color if club is not None else "",
        "secondary_color": club.secondary_color if club is not None else "",
        "logo_source": club.logo_path if club is not None else "",
        "accent_color": choose_safe_branding_accent(club.primary_color if club is not None else "", club.secondary_color if club is not None else ""),
        "matchup_color": choose_safe_branding_accent(club.primary_color if club is not None else "", club.secondary_color if club is not None else ""),
        "branding_applied": club is not None,
        "club_resolution_notes": resolution.notes,
        "resolver": "tournament_page_fallback",
    }


def tournament_matchup_branding_context(
    team_a: str,
    team_b: str,
    registry: list[club_branding.ClubBranding] | None = None,
) -> dict[str, dict[str, object]]:
    clubs = registry if registry is not None else load_tournament_branding_registry()
    shared_helper = getattr(dashboard, "matchup_branding_context", None)
    if callable(shared_helper):
        try:
            return shared_helper(team_a, team_b, clubs)
        except Exception:
            pass
    return {
        team_a: tournament_team_branding_context(team_a, clubs),
        team_b: tournament_team_branding_context(team_b, clubs),
    }


def render_tournament_branding_header(
    team: str,
    branding_context: dict[str, object],
    *,
    favored: bool = False,
    compact: bool = False,
) -> None:
    shared_helper = getattr(dashboard, "render_team_branding_header", None)
    if callable(shared_helper):
        try:
            shared_helper(team, branding_context, favored=favored, compact=compact)
            return
        except Exception:
            pass
    accent = str(branding_context.get("matchup_color") or branding_context.get("accent_color") or "")
    club_name = str(branding_context.get("club_name") or "")
    logo_path = str(branding_context.get("logo_path") or "")
    border = accent or ("#16a34a" if favored else "#d1d5db")
    background = "#f0fdf4" if favored else "#ffffff"
    padding = "0.30rem 0.45rem" if compact else "0.45rem 0.60rem"
    with st.container(border=True):
        st.markdown(
            f"<div style='border-left:4px solid {border};background:{background};padding:{padding};"
            f"border-radius:6px;margin-bottom:0.25rem;'>",
            unsafe_allow_html=True,
        )
        cols = st.columns([0.18, 0.82]) if logo_path and Path(logo_path).exists() else st.columns([0.01, 0.99])
        with cols[0]:
            if logo_path and Path(logo_path).exists():
                st.image(logo_path, width=24)
        with cols[1]:
            st.markdown(
                f"<div style='font-weight:800;color:#111827;overflow-wrap:anywhere;'>{team}</div>",
                unsafe_allow_html=True,
            )
            if club_name:
                st.caption(club_name)
        st.markdown("</div>", unsafe_allow_html=True)


def render_compact_bracket_team_row(
    team: str,
    branding_context: dict[str, object],
    primary_text: str,
    secondary_text: str,
    *,
    favored: bool = False,
    completed: bool = False,
    subdued: bool = False,
) -> None:
    logo_path = str(branding_context.get("logo_path") or "")
    accent = choose_safe_branding_accent(
        str(branding_context.get("primary_color") or ""),
        str(branding_context.get("secondary_color") or ""),
    )
    text_color = accent or "#111827"
    stripe = accent if accent else ("#16a34a" if favored else "#d1d5db")
    background = "#f0fdf4" if completed and favored else "#f9fafb" if completed else "#ffffff"
    opacity = "0.72" if subdued and not favored else "1"
    with st.container():
        if stripe:
            st.markdown(
                f"<div style='height:2px;background:{stripe};border-radius:999px;margin-bottom:0.35rem;'></div>",
                unsafe_allow_html=True,
            )
        cols = st.columns([0.08, 0.92])
        with cols[0]:
            if logo_path and Path(logo_path).exists():
                st.image(logo_path, width=22)
            else:
                st.markdown("<div style='width:22px;height:22px;'></div>", unsafe_allow_html=True)
        with cols[1]:
            st.markdown(
                (
                    f"<div style='background:{background};opacity:{opacity};padding:0.02rem 0.05rem;border-radius:6px;'>"
                    f"<div style='font-weight:850;color:{text_color};line-height:1.08;overflow-wrap:anywhere;'>"
                    f"{html.escape(primary_text)}</div>"
                    f"<div style='font-size:0.78rem;color:#4b5563;line-height:1.1;'>"
                    f"{html.escape(secondary_text)}</div>"
                    "</div>"
                ),
                unsafe_allow_html=True,
            )


def choose_safe_branding_accent(primary_color: str, secondary_color: str = "") -> str:
    for color in (primary_color, secondary_color):
        if color and not is_near_white_color(color):
            return color
    return ""


def is_near_white_color(color: str) -> bool:
    text = str(color).strip().lstrip("#")
    if len(text) != 6:
        return False
    try:
        red = int(text[0:2], 16)
        green = int(text[2:4], 16)
        blue = int(text[4:6], 16)
    except ValueError:
        return False
    return red >= 230 and green >= 230 and blue >= 230


def available_competition_configs(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        [
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in {".yml", ".yaml"}
        ],
        key=lambda path: path.name,
    )


def competition_config_status(configs: list[Path]) -> str:
    if not configs:
        return "No saved competition configs found."
    count = len(configs)
    return f"{count} saved competition config{'s' if count != 1 else ''} found."


def render_no_configs_message() -> None:
    with st.container(border=True):
        st.subheader("Simulator foundation ready")
        st.write(
            "No saved competition configs were found yet. Add YAML files to "
            f"`{dashboard.scoped_directory(Path('config/competitions'))}/` "
            "to preview playoff divisions or weekend tournaments."
        )
        st.caption(
            "Configs support playoffs, tournament divisions, seeds, matchup pairs, persisted winners, "
            "and configurable game formats."
        )


def render_competition_builder(data: dict[str, pd.DataFrame], configs: list[Path]) -> None:
    st.subheader("Competition Builder")
    with st.expander("Create or update a saved competition", expanded=not configs):
        team_options = league_team_options(data)
        if not team_options:
            st.info("Team list is unavailable until processed Power Rating or ELO data exists.")
            return
        initial_config = load_builder_initial_config(configs)
        initial_teams, initial_seeds = builder_initial_teams_and_seeds(initial_config, team_options)
        col1, col2 = st.columns(2)
        competition_name = col1.text_input(
            "Competition name",
            initial_config.competition_name if initial_config else "New CVYL Playoff Division",
            key=builder_field_key(initial_config, "competition_name"),
        )
        competition_type_options = ["Playoffs", "Tournament"]
        initial_type = "Tournament" if initial_config and initial_config.competition_type == "tournament" else "Playoffs"
        competition_type_label = col2.selectbox(
            "Competition type",
            competition_type_options,
            index=competition_type_options.index(initial_type),
            key=builder_field_key(initial_config, "competition_type"),
        )
        division_name = st.text_input(
            "Division name",
            initial_config.division_name if initial_config else f"{dashboard.AGE_GROUPS[dashboard.selected_age_group()]} Division",
            key=builder_field_key(initial_config, "division_name"),
        )
        selected_teams = st.multiselect(
            "Teams",
            team_options,
            default=initial_teams,
            key=builder_multiselect_key(initial_config),
            help="Seed controls update immediately when teams are added or removed.",
        )
        st.caption("Assign seeds as 1 through the number of selected teams. Seed 1 is the top seed.")

        seed_values = render_reactive_seed_controls(selected_teams, initial_seeds, initial_config)
        seed_errors = validate_seed_values(selected_teams, seed_values)
        for error in seed_errors:
            st.error(error)

        col1, col2 = st.columns(2)
        initial_game_format = (
            "Running-time game"
            if initial_config and initial_config.game_format == "running_time"
            else "Standard game"
        )
        game_format_label = col1.selectbox(
            "Game format",
            ["Standard game", "Running-time game"],
            index=0 if initial_game_format == "Standard game" else 1,
            key=builder_field_key(initial_config, "game_format"),
            help="Running-time games use a lower scoring environment multiplier for tournament previews.",
        )
        game_minutes = int(
            col2.number_input(
                "Game length",
                min_value=1,
                max_value=120,
                value=initial_config.game_minutes
                if initial_config
                else 48
                if game_format_label == "Standard game"
                else 32,
                step=1,
                key=builder_field_key(initial_config, "game_minutes"),
            )
        )
        filename = st.text_input(
            "Config filename",
            f"{safe_competition_id(competition_name)}.yml"
            if initial_config is None
            else f"{safe_competition_id(initial_config.competition_name)}.yml",
            key=builder_field_key(initial_config, "filename"),
        )
        overwrite = st.checkbox(
            "Overwrite existing config if it already exists",
            value=True,
            key=builder_field_key(initial_config, "overwrite"),
        )
        if competition_type_label == "Tournament":
            st.info("Pool-stage tournament simulation coming soon. Builder currently creates a bracket-style preview config.")

        if st.button("Save competition config", key=builder_field_key(initial_config, "save")):
            if seed_errors:
                st.error("Fix seed/order errors before saving.")
            else:
                save_builder_submission(
                    competition_name=competition_name,
                    competition_type_label=competition_type_label,
                    division_name=division_name,
                    selected_teams=selected_teams,
                    seed_values=seed_values,
                    game_format_label=game_format_label,
                    game_minutes=game_minutes,
                    filename=filename,
                    overwrite=overwrite,
                )

    if configs:
        with st.expander("Manage saved competitions", expanded=False):
            selected = st.selectbox(
                "Saved competition",
                configs,
                format_func=lambda path: path.name,
                key=dashboard.scope_key("manage_competition_config"),
            )
            st.caption("Existing competitions can be selected above for immediate simulation.")
            if st.checkbox("Enable delete for selected config", key=dashboard.scope_key("competition_enable_delete")):
                if st.button("Delete selected competition config", key=dashboard.scope_key("competition_delete")):
                    try:
                        selected.unlink()
                        st.success(f"Deleted {selected.name}. Refresh the page to update the config list.")
                    except OSError as exc:
                        st.error(f"Could not delete config: {exc}")


def save_builder_submission(
    *,
    competition_name: str,
    competition_type_label: str,
    division_name: str,
    selected_teams: list[str],
    seed_values: dict[str, int],
    game_format_label: str,
    game_minutes: int,
    filename: str,
    overwrite: bool,
) -> Path | None:
    try:
        config = competition_config_from_builder_inputs(
            competition_name=competition_name,
            competition_type_label=competition_type_label,
            division_name=division_name,
            selected_teams=selected_teams,
            seed_values=seed_values,
            game_format_label=game_format_label,
            game_minutes=game_minutes,
        )
        output_path = competition_config_path(filename or f"{safe_competition_id(competition_name)}.yml")
        if output_path.exists() and not overwrite:
            st.error("That config already exists. Enable overwrite or choose another filename.")
            return None
        save_competition_config(config, output_path)
    except ValueError as exc:
        st.error(f"Competition config could not be saved: {exc}")
        return None
    st.success(
        f"Saved {output_path.name}. Select it from the dropdown, then run the simulation when ready."
    )
    return output_path


def render_simulation_settings(
    config: CompetitionConfig,
    power_ratings: pd.DataFrame,
    config_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    st.subheader("Simulation Settings")
    with st.container(border=True):
        depth_label = st.selectbox(
            "Simulation Depth",
            list(SIMULATION_DEPTH_OPTIONS.keys()),
            index=1,
            key=dashboard.scope_key("competition_simulation_depth"),
            help=SIMULATION_DEPTH_HELP,
        )
        if depth_label == "Deep":
            st.caption("Deep simulations may take a little longer on Streamlit Cloud.")
        with st.expander("Advanced simulation options", expanded=False):
            random_seed = int(
                st.number_input(
                    "Random Seed",
                    min_value=1,
                    max_value=999999,
                    value=42,
                    step=1,
                    key=dashboard.scope_key("competition_random_seed"),
                    help=RANDOM_SEED_HELP,
                )
            )
        settings = simulation_settings(
            config_path=config_path,
            depth_label=depth_label,
            random_seed=random_seed,
            config=config,
            power_ratings=power_ratings,
        )
        result = stored_simulation_result(config_path)
        inputs_changed = result is not None and simulation_inputs_changed(settings)
        if result is not None and simulation_settings_changed(settings) and not inputs_changed:
            st.caption("Settings changed. Run simulation again to update results.")
        run = st.button("Run Tournament Simulation", key=dashboard.scope_key("run_tournament_simulation"))
        if run or inputs_changed:
            try:
                validate_simulation_ready(config, power_ratings)
            except ValueError as exc:
                st.error(str(exc))
                return result
            with st.spinner("Simulating playoff paths..."):
                simulation, summary = build_competition_simulation(
                    config,
                    power_ratings,
                    simulations=simulation_depth_runs(depth_label),
                    random_seed=random_seed,
                )
            store_simulation_result(settings, simulation, summary)
            return simulation, summary
        if result is None:
            st.info("Choose settings, then run the tournament simulation to preview playoff paths.")
            return None
        return result


def simulation_depth_runs(label: str) -> int:
    return SIMULATION_DEPTH_OPTIONS.get(str(label), SIMULATION_DEPTH_OPTIONS["Standard recommended"])


def simulation_settings(
    *,
    config_path: Path,
    depth_label: str,
    random_seed: int,
    config: CompetitionConfig | None = None,
    power_ratings: pd.DataFrame | None = None,
) -> dict[str, object]:
    policy = competition.load_model_policy()
    return {
        "config_path": str(config_path),
        "probability_model": policy.probability_model,
        "config_signature": competition_simulation_signature(config) if config is not None else None,
        "power_rating_signature": tuple(
            (team, *rating_and_observed(find_power_rating_row(power_ratings, team), policy))
            for team in config.teams
        ) if config is not None and power_ratings is not None else None,
        "depth_label": str(depth_label),
        "runs": simulation_depth_runs(depth_label),
        "random_seed": int(random_seed),
    }


def competition_simulation_signature(config: CompetitionConfig) -> tuple[object, ...]:
    rounds = tuple(
        (
            bracket_round.name,
            tuple(
                (
                    matchup.matchup_id,
                    matchup.team_a,
                    matchup.team_b,
                    matchup.completed_winner,
                    matchup.team_a_source,
                    matchup.team_b_source,
                )
                for matchup in bracket_round.matchups
            ),
        )
        for bracket_round in config.bracket_rounds
    )
    return (
        config.competition_name,
        config.competition_type,
        config.division_name,
        tuple(config.teams),
        tuple(sorted(config.seeds.items())),
        rounds,
        config.game_format,
        int(config.game_minutes),
        float(config.scoring_environment_multiplier),
    )


def recorded_winners_key(config_path: Path) -> str:
    return dashboard.scope_key(f"competition_recorded_winners::{Path(config_path).resolve()}")


def recorded_winners(config_path: Path) -> dict[str, dict[str, object]]:
    payload = st.session_state.get(recorded_winners_key(config_path), {})
    return payload if isinstance(payload, dict) else {}


def recorded_matchup_result(config_path: Path, matchup_id: str) -> dict[str, object]:
    result = recorded_winners(config_path).get(matchup_id, {})
    return result if isinstance(result, dict) else {}


def record_matchup_winner(
    config_path: Path,
    matchup: MatchupConfig,
    winner: str,
    *,
    team_a_score: int | None = None,
    team_b_score: int | None = None,
) -> None:
    if winner not in {matchup.team_a, matchup.team_b}:
        raise ValueError("Winner must be one of the two matchup teams.")
    winners = dict(recorded_winners(config_path))
    winners[matchup.matchup_id] = {
        "winner": winner,
        "team_a": matchup.team_a,
        "team_b": matchup.team_b,
        "team_a_score": team_a_score,
        "team_b_score": team_b_score,
    }
    st.session_state[recorded_winners_key(config_path)] = winners


def clear_matchup_winner(config_path: Path, matchup_id: str) -> None:
    winners = dict(recorded_winners(config_path))
    winners.pop(matchup_id, None)
    st.session_state[recorded_winners_key(config_path)] = winners


def effective_completed_winner(config_path: Path, matchup: MatchupConfig) -> str | None:
    result = recorded_matchup_result(config_path, matchup.matchup_id)
    if not is_playable_matchup(matchup.team_a, matchup.team_b):
        return None
    winner = matching_recorded_winner(result, matchup.team_a, matchup.team_b) or matchup.completed_winner
    return str(winner) if winner in {matchup.team_a, matchup.team_b} else None


def matching_recorded_winner(result: dict[str, object], team_a: str, team_b: str) -> str | None:
    if "team_a" in result and (result["team_a"], result.get("team_b")) != (team_a, team_b):
        return None
    winner = result.get("winner")
    return str(winner) if winner in {team_a, team_b} else None


def matchup_widget_key(prefix: str, config_path: Path, matchup_id: str) -> str:
    return dashboard.scope_key(f"{prefix}_{safe_competition_id(Path(config_path).stem)}_{safe_competition_id(matchup_id)}")


def apply_recorded_winners_to_config(config: CompetitionConfig, config_path: Path) -> CompetitionConfig:
    return resolved_competition_config(config, config_path, placeholders=False)


def resolved_competition_config(
    config: CompetitionConfig,
    config_path: Path,
    *,
    placeholders: bool,
) -> CompetitionConfig:
    winners = recorded_winners(config_path)
    rounds: list[BracketRoundConfig] = []
    completed_by_id: dict[str, str] = {}
    persisted_by_id: dict[str, str] = {}
    previous_round_matchups: list[MatchupConfig] = []
    for bracket_round in config.bracket_rounds:
        matchups: list[MatchupConfig] = []
        sources = competition.bracket_round_sources(bracket_round, previous_round_matchups)
        for matchup in bracket_round.matchups:
            source_a, source_b = sources[matchup.matchup_id]
            team_a = resolved_team_slot(matchup.team_a, source_a, previous_round_matchups, completed_by_id, placeholders)
            team_b = resolved_team_slot(matchup.team_b, source_b, previous_round_matchups, completed_by_id, placeholders)
            persisted_a = persisted_by_id.get(source_a) if source_a else matchup.team_a
            persisted_b = persisted_by_id.get(source_b) if source_b else matchup.team_b
            if matchup.completed_winner and matchup.completed_winner in {persisted_a, persisted_b}:
                persisted_by_id[matchup.matchup_id] = matchup.completed_winner
            ready = all(source is None or source in completed_by_id for source in (source_a, source_b))
            winner = None
            if ready:
                winner = matching_recorded_winner(winners.get(matchup.matchup_id, {}), team_a, team_b)
                if winner is None and (team_a, team_b) == (persisted_a, persisted_b) and matchup.completed_winner in {team_a, team_b}:
                    winner = matchup.completed_winner
            matchups.append(
                MatchupConfig(
                    matchup_id=matchup.matchup_id,
                    team_a=team_a,
                    team_b=team_b,
                    completed_winner=str(winner) if winner else None,
                    team_a_source=source_a,
                    team_b_source=source_b,
                )
            )
            if winner and winner in {team_a, team_b}:
                completed_by_id[matchup.matchup_id] = str(winner)
        rounds.append(BracketRoundConfig(bracket_round.name, matchups))
        previous_round_matchups = matchups
    return CompetitionConfig(
        competition_name=config.competition_name,
        competition_type=config.competition_type,
        division_name=config.division_name,
        teams=config.teams,
        seeds=config.seeds,
        bracket_rounds=rounds,
        game_format=config.game_format,
        game_minutes=config.game_minutes,
        scoring_environment_multiplier=config.scoring_environment_multiplier,
    )


def resolved_team_slot(
    slot_text: str,
    matchup_id: str | None,
    previous_round_matchups: list[MatchupConfig],
    completed_by_id: dict[str, str],
    placeholders: bool,
) -> str:
    if matchup_id and matchup_id in completed_by_id:
        return completed_by_id[matchup_id]
    if matchup_id and placeholders:
        return friendly_waiting_placeholder(matchup_id, previous_round_matchups)
    if matchup_id:
        return f"Winner of {matchup_id}"
    return str(slot_text)


def friendly_waiting_placeholder(matchup_id: str, previous_round_matchups: list[MatchupConfig]) -> str:
    for index, matchup in enumerate(previous_round_matchups, start=1):
        if matchup.matchup_id == matchup_id:
            return f"Winner of prior matchup {index}"
    return f"Winner of {matchup_id}"


def competition_champion(config: CompetitionConfig) -> str | None:
    if not config.bracket_rounds:
        return None
    final_round = config.bracket_rounds[-1]
    if len(final_round.matchups) != 1:
        return None
    return final_round.matchups[0].completed_winner


def stored_simulation_result(config_path: Path) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    payload = st.session_state.get(dashboard.scope_key(SIMULATION_RESULT_KEY))
    if not isinstance(payload, dict) or payload.get("config_path") != str(config_path):
        return None
    simulation = payload.get("simulation")
    summary = payload.get("summary")
    if isinstance(simulation, pd.DataFrame) and isinstance(summary, pd.DataFrame):
        return simulation, summary
    return None


def store_simulation_result(
    settings: dict[str, object],
    simulation: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    st.session_state[dashboard.scope_key(SIMULATION_SETTINGS_KEY)] = settings
    st.session_state[dashboard.scope_key(SIMULATION_RESULT_KEY)] = {
        "config_path": settings["config_path"],
        "simulation": simulation,
        "summary": summary,
    }


def simulation_settings_changed(settings: dict[str, object]) -> bool:
    previous = st.session_state.get(dashboard.scope_key(SIMULATION_SETTINGS_KEY))
    return previous is not None and previous != settings


def simulation_results_changed_due_to_bracket(settings: dict[str, object]) -> bool:
    previous = st.session_state.get(dashboard.scope_key(SIMULATION_SETTINGS_KEY))
    if not isinstance(previous, dict):
        return False
    return (
        previous.get("config_path") == settings.get("config_path")
        and previous.get("config_signature") != settings.get("config_signature")
    )


def simulation_inputs_changed(settings: dict[str, object]) -> bool:
    previous = st.session_state.get(dashboard.scope_key(SIMULATION_SETTINGS_KEY))
    if not isinstance(previous, dict) or previous.get("config_path") != settings.get("config_path"):
        return False
    return simulation_results_changed_due_to_bracket(settings) or (
        previous.get("power_rating_signature") != settings.get("power_rating_signature")
        or previous.get("probability_model") != settings.get("probability_model")
    )


def should_run_simulation(run_clicked: bool, validation_error: str | None = None) -> bool:
    return bool(run_clicked) and not validation_error


def validate_simulation_ready(config: CompetitionConfig, power_ratings: pd.DataFrame) -> None:
    if not config.teams or len(config.teams) < 2:
        raise ValueError("Select at least two teams before running a simulation.")
    if not config.bracket_rounds:
        raise ValueError("This config does not include bracket rounds yet.")
    if power_ratings.empty:
        raise ValueError("Power Rating data is unavailable. Run the data pipeline first.")
    competition.validate_competition_config(config)
    if dashboard.selected_age_group() == "u14":
        rated = set(power_ratings["team"].dropna().astype(str))
        missing = sorted(set(config.teams) - rated)
        if missing:
            raise ValueError(f"These teams are not in the selected U14 ratings: {', '.join(missing)}")


def load_builder_initial_config(configs: list[Path]) -> CompetitionConfig | None:
    if not configs:
        return None
    try:
        return load_competition_config(configs[0])
    except ValueError:
        return None


def builder_initial_teams_and_seeds(
    config: CompetitionConfig | None,
    team_options: list[str],
) -> tuple[list[str], dict[str, int]]:
    if config is None:
        teams = team_options[: min(4, len(team_options))]
        return teams, {team: index + 1 for index, team in enumerate(teams)}
    available = set(team_options)
    teams = [team for team in config.teams if team in available]
    seeds = reconcile_seed_values(teams, config.seeds)
    return teams, seeds


def builder_multiselect_key(config: CompetitionConfig | None) -> str:
    suffix = safe_competition_id(config.competition_name) if config else "new"
    return dashboard.scope_key(f"builder_selected_teams_{suffix}")


def builder_seed_key(config: CompetitionConfig | None, team: str) -> str:
    suffix = safe_competition_id(config.competition_name) if config else "new"
    return dashboard.scope_key(f"builder_seed_{suffix}_{safe_competition_id(team)}")


def builder_field_key(config: CompetitionConfig | None, field: str) -> str:
    suffix = safe_competition_id(config.competition_name) if config else "new"
    return dashboard.scope_key(f"builder_{field}_{suffix}")


def render_reactive_seed_controls(
    selected_teams: list[str],
    initial_seeds: dict[str, int],
    initial_config: CompetitionConfig | None,
) -> dict[str, int]:
    seed_values = reconcile_seed_state(selected_teams, initial_seeds, initial_config)
    if not selected_teams:
        return seed_values
    seed_columns = st.columns(min(4, max(1, len(selected_teams))))
    for index, team in enumerate(selected_teams):
        key = builder_seed_key(initial_config, team)
        with seed_columns[index % len(seed_columns)]:
            seed_values[team] = int(
                st.number_input(
                    f"Seed: {team}",
                    min_value=1,
                    max_value=max(1, len(selected_teams)),
                    value=bounded_seed(seed_values.get(team, index + 1), len(selected_teams)),
                    step=1,
                    key=key,
                )
            )
    return {team: seed_values[team] for team in selected_teams}


def reconcile_seed_state(
    selected_teams: list[str],
    initial_seeds: dict[str, int],
    initial_config: CompetitionConfig | None,
) -> dict[str, int]:
    current = {}
    for team in selected_teams:
        key = builder_seed_key(initial_config, team)
        if key in st.session_state:
            current[team] = int(st.session_state[key])
        elif team in initial_seeds:
            current[team] = int(initial_seeds[team])
    reconciled = reconcile_seed_values(selected_teams, current)
    apply_reconciled_seed_state(selected_teams, reconciled, initial_config)
    return reconciled


def apply_reconciled_seed_state(
    selected_teams: list[str],
    reconciled: dict[str, int],
    initial_config: CompetitionConfig | None,
) -> None:
    selected_keys = {builder_seed_key(initial_config, team) for team in selected_teams}
    suffix = safe_competition_id(initial_config.competition_name) if initial_config else "new"
    prefix = dashboard.scope_key(f"builder_seed_{suffix}_")
    signature_key = dashboard.scope_key(f"builder_seed_signature_{suffix}")
    signature = seed_selection_signature(selected_teams)
    state_changed = st.session_state.get(signature_key) != signature

    for key in [key for key in list(st.session_state.keys()) if str(key).startswith(prefix)]:
        if key not in selected_keys and state_changed:
            del st.session_state[key]

    for team, seed in reconciled.items():
        key = builder_seed_key(initial_config, team)
        if st.session_state.get(key) != seed:
            st.session_state[key] = seed
            state_changed = True
    if st.session_state.get(signature_key) != signature:
        st.session_state[signature_key] = signature


def seed_selection_signature(selected_teams: list[str]) -> tuple[str, ...]:
    return tuple(selected_teams)


def reconciled_seed_values(selected_teams: list[str], seed_values: dict[str, int]) -> dict[str, int]:
    return reconcile_seed_values(selected_teams, seed_values)


def reconcile_seed_values(selected_teams: list[str], existing_seeds: dict[str, int]) -> dict[str, int]:
    reconciled: dict[str, int] = {}
    used: set[int] = set()
    for team in selected_teams:
        seed = existing_seeds.get(team)
        if seed is not None and 1 <= int(seed) <= len(selected_teams) and int(seed) not in used:
            reconciled[team] = int(seed)
            used.add(int(seed))
    next_seed = 1
    for team in selected_teams:
        if team in reconciled:
            continue
        while next_seed in used:
            next_seed += 1
        reconciled[team] = next_seed
        used.add(next_seed)
    return reconciled


def validate_seed_values(selected_teams: list[str], seed_values: dict[str, int]) -> list[str]:
    errors: list[str] = []
    if len(selected_teams) < 2:
        errors.append("Select at least two teams.")
    if len(set(selected_teams)) != len(selected_teams):
        errors.append("Duplicate teams are not allowed.")
    missing = [team for team in selected_teams if team not in seed_values or pd.isna(seed_values.get(team))]
    if missing:
        errors.append(f"Missing seed values for: {', '.join(missing)}.")
    seeds = [int(seed_values[team]) for team in selected_teams if team in seed_values and not pd.isna(seed_values[team])]
    if len(seeds) != len(set(seeds)):
        errors.append("Duplicate seeds are not allowed.")
    invalid = [seed for seed in seeds if seed < 1 or seed > max(1, len(selected_teams))]
    if invalid:
        errors.append("Seeds must be between 1 and the number of selected teams.")
    return errors


def bounded_seed(seed: object, team_count: int) -> int:
    try:
        value = int(seed)
    except (TypeError, ValueError):
        value = 1
    return max(1, min(max(1, team_count), value))


def competition_config_from_builder_inputs(
    *,
    competition_name: str,
    competition_type_label: str,
    division_name: str,
    selected_teams: list[str],
    seed_values: dict[str, int],
    game_format_label: str,
    game_minutes: int,
) -> CompetitionConfig:
    seeded_teams = [(team, int(seed_values.get(team, index + 1))) for index, team in enumerate(selected_teams)]
    return build_seeded_competition_config(
        competition_name=competition_name,
        competition_type=competition_type_from_label(competition_type_label),
        division_name=division_name,
        seeded_teams=seeded_teams,
        game_format=game_format_from_label(game_format_label),
        game_minutes=game_minutes,
        scoring_environment_multiplier=scoring_multiplier_from_game_format(game_format_label),
    )


def competition_config_path(filename: str) -> Path:
    safe_name = Path(filename).name
    if not safe_name.endswith((".yml", ".yaml")):
        safe_name = f"{safe_name}.yml"
    return dashboard.scoped_directory(COMPETITIONS_DIR) / safe_name


def league_team_options(data: dict[str, pd.DataFrame]) -> list[str]:
    for key in ["power_ratings", "ratings"]:
        frame = data.get(key, pd.DataFrame())
        if not frame.empty and "team" in frame.columns:
            return sorted(frame["team"].dropna().astype(str).unique().tolist())
    return []


def competition_type_from_label(label: str) -> str:
    return "tournament" if str(label).strip().casefold().startswith("tournament") else "playoffs"


def game_format_from_label(label: str) -> str:
    return "running_time" if "running" in str(label).casefold() else "standard"


def scoring_multiplier_from_game_format(label: str) -> float:
    return 0.75 if game_format_from_label(label) == "running_time" else 1.0


def safe_competition_id(name: str) -> str:
    shared_helper = getattr(competition, "safe_competition_id", None)
    if callable(shared_helper):
        return str(shared_helper(name))
    slug = re.sub(r"[^a-z0-9]+", "_", str(name).strip().casefold()).strip("_")
    return slug or "competition"


def build_seeded_competition_config(
    *,
    competition_name: str,
    competition_type: str,
    division_name: str,
    seeded_teams: list[tuple[str, int]],
    game_format: str = "standard",
    game_minutes: int = 48,
    scoring_environment_multiplier: float = 1.0,
) -> CompetitionConfig:
    shared_helper = getattr(competition, "build_seeded_competition_config", None)
    if callable(shared_helper):
        return shared_helper(
            competition_name=competition_name,
            competition_type=competition_type,
            division_name=division_name,
            seeded_teams=seeded_teams,
            game_format=game_format,
            game_minutes=game_minutes,
            scoring_environment_multiplier=scoring_environment_multiplier,
        )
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
    shared_helper = getattr(competition, "validate_builder_inputs", None)
    if callable(shared_helper):
        shared_helper(
            competition_name=competition_name,
            competition_type=competition_type,
            division_name=division_name,
            seeded_teams=seeded_teams,
            game_minutes=game_minutes,
        )
        return
    if not competition_name.strip():
        raise ValueError("competition name is required.")
    if competition_type.strip().casefold() not in {"playoffs", "tournament"}:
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
    return competition.build_seeded_bracket_rounds(seeded_teams)


def round_name_for_matchups(matchup_count: int) -> str:
    return competition.round_name_for_matchups(matchup_count)


def save_competition_config(config: CompetitionConfig, path: str | Path) -> Path:
    shared_helper = getattr(competition, "save_competition_config", None)
    if callable(shared_helper):
        return shared_helper(config, path)
    validate_helper = getattr(competition, "validate_competition_config", None)
    if callable(validate_helper):
        validate_helper(config)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(competition_config_to_dict(config), file, sort_keys=False)
    return output_path


def competition_config_to_dict(config: CompetitionConfig) -> dict[str, object]:
    shared_helper = getattr(competition, "competition_config_to_dict", None)
    if callable(shared_helper):
        return shared_helper(config)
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


def render_competition_overview(config: CompetitionConfig) -> None:
    st.subheader("Competition Overview")
    with st.container(border=True):
        cols = st.columns(4)
        cols[0].metric("Competition", config.competition_name)
        cols[1].metric("Type", config.competition_type.title())
        cols[2].metric("Division", config.division_name)
        cols[3].metric("Teams", len(config.teams))

        cols = st.columns(4)
        cols[0].metric("Game Format", config.game_format.replace("_", " ").title())
        cols[1].metric("Game Length", f"{config.game_minutes} min")
        cols[2].metric("Scoring Multiplier", f"{config.scoring_environment_multiplier:.2f}")
        cols[3].metric("Persisted Winners", persisted_winner_count(config))

        st.caption("Seeds")
        seeds = seed_table(config)
        st.dataframe(
            seeds,
            column_config={"seed": "Seed", "team": "Team"},
            use_container_width=True,
            hide_index=True,
        )


def seed_table(config: CompetitionConfig) -> pd.DataFrame:
    rows = [{"seed": config.seeds.get(team), "team": team} for team in config.teams]
    return pd.DataFrame(rows).sort_values(["seed", "team"], na_position="last", ignore_index=True)


def persisted_winner_count(config: CompetitionConfig) -> int:
    return sum(
        1
        for bracket_round in config.bracket_rounds
        for matchup in bracket_round.matchups
        if matchup.completed_winner
    )


def render_tournament_outlook(
    config: CompetitionConfig,
    simulation: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    st.subheader("Tournament Outlook")
    outlook = tournament_outlook_cards(config, simulation, summary)
    if not outlook:
        st.info("Tournament outlook is limited until matchup probabilities are available.")
        return
    columns = st.columns(min(3, len(outlook)))
    for index, card in enumerate(outlook):
        with columns[index % len(columns)]:
            render_outlook_card(card)


def tournament_outlook_cards(
    config: CompetitionConfig,
    simulation: pd.DataFrame,
    summary: pd.DataFrame,
) -> list[dict[str, str]]:
    cards: list[dict[str, str]] = []
    if not summary.empty:
        favorite = summary.sort_values(["championship_probability", "seed"], ascending=[False, True]).iloc[0]
        cards.append(
            {
                "label": "Title Favorite",
                "headline": str(favorite["team"]),
                "body": f"Leads the field at {float(favorite['championship_probability']):.1%} championship probability.",
                "detail": f"Seed {format_seed(favorite.get('seed'))}",
            }
        )

        finalists = most_likely_finalists(summary)
        if finalists:
            cards.append(
                {
                    "label": "Most Likely Finalists",
                    "headline": " vs ".join(finalists),
                    "body": "The simulation most often points to this finals profile.",
                    "detail": "Based on fixed-seed Monte Carlo runs.",
                }
            )

        dark_horse = dark_horse_team(summary)
        if dark_horse is not None:
            cards.append(
                {
                    "label": "Dark Horse Team",
                    "headline": str(dark_horse["team"]),
                    "body": "A lower seed with enough title path to watch.",
                    "detail": f"Seed {format_seed(dark_horse.get('seed'))} | Title chance {float(dark_horse['championship_probability']):.1%}",
                }
            )

    if not simulation.empty:
        upset = highest_upset_risk_matchup(simulation)
        if upset is not None:
            cards.append(
                {
                    "label": "Upset Watch",
                    "headline": f"{upset['team_a']} vs {upset['team_b']}",
                    "body": "This matchup carries the highest lower-seed path to an upset.",
                    "detail": f"Upset likelihood {float(upset['upset_likelihood']):.1%}",
                }
            )

        favorite = strongest_favorite_matchup(simulation)
        if favorite is not None:
            cards.append(
                {
                    "label": "Strongest Favorite",
                    "headline": str(favorite["expected_winner"]),
                    "body": "The model sees the clearest first-look edge here.",
                    "detail": f"{favorite['team_a']} vs {favorite['team_b']}",
                }
            )

        tight = tightest_projected_matchup(simulation)
        if tight is not None:
            cards.append(
                {
                    "label": "Tightest Matchup",
                    "headline": f"{tight['team_a']} vs {tight['team_b']}",
                    "body": "This one profiles as the closest projected contest.",
                    "detail": f"Favorite edge {favorite_edge(tight):.1%}",
                }
            )
    return cards[:6]


def render_outlook_card(card: dict[str, str]) -> None:
    with st.container(border=True):
        st.markdown(f"**{card['label']}**")
        st.write(card["headline"])
        st.caption(card["body"])
        st.caption(card["detail"])


def render_road_to_championship(
    config: CompetitionConfig,
    simulation: pd.DataFrame,
    summary: pd.DataFrame,
    config_path: Path,
    data: dict[str, pd.DataFrame],
) -> None:
    st.subheader("Road to the Championship")
    if simulation.empty:
        st.info("Bracket path preview is not available for this competition yet.")
        return
    with st.container(border=True):
        champion = competition_champion(config)
        if champion:
            st.success(f"Champion recorded: {champion}")
        st.caption(most_likely_path_story(config, simulation, summary))
        render_bracket_progression(config, simulation, summary, config_path, data)

    roadblocks = roadblock_cards(config, simulation, summary)
    if roadblocks:
        st.markdown("**Roadblocks & Danger Zones**")
        columns = st.columns(min(3, len(roadblocks)))
        for index, card in enumerate(roadblocks):
            with columns[index % len(columns)]:
                render_outlook_card(card)

    favorites = championship_favorite_cards(summary)
    if favorites:
        st.markdown("**Championship Favorites**")
        columns = st.columns(min(3, len(favorites)))
        for index, card in enumerate(favorites):
            with columns[index % len(columns)]:
                render_championship_favorite_card(card)


def render_bracket_progression(
    config: CompetitionConfig,
    simulation: pd.DataFrame,
    summary: pd.DataFrame,
    config_path: Path,
    data: dict[str, pd.DataFrame],
) -> None:
    columns = st.columns(max(1, len(config.bracket_rounds)))
    for column, bracket_round in zip(columns, config.bracket_rounds, strict=False):
        with column:
            st.markdown(f"**{bracket_round.name}**")
            if not bracket_round.matchups:
                st.caption("No matchups configured.")
                continue
            for matchup_config in bracket_round.matchups:
                matchup = matchup_simulation_row(simulation, bracket_round.name, matchup_config)
                render_bracket_matchup_card(matchup, config, summary, matchup_config, config_path, data)


def render_bracket_matchup_card(
    matchup: pd.Series,
    config: CompetitionConfig,
    summary: pd.DataFrame,
    matchup_config: MatchupConfig | None = None,
    config_path: Path | None = None,
    data: dict[str, pd.DataFrame] | None = None,
) -> None:
    favorite = str(matchup["expected_winner"])
    team_a = str(matchup["team_a"])
    team_b = str(matchup["team_b"])
    team_a_probability = float(matchup.get("team_a_win_probability", 0.5))
    completed_winner = completed_winner_for_matchup(matchup, matchup_config, config_path)
    branding_contexts = tournament_matchup_branding_context(team_a, team_b)
    seed_a = format_seed(config.seeds.get(team_a))
    seed_b = format_seed(config.seeds.get(team_b))
    with st.container(border=True):
        if completed_winner:
            score_text = recorded_score_text(config_path, matchup_config) if config_path and matchup_config else ""
            score_margin = recorded_score_margin(config_path, matchup_config) if config_path and matchup_config else None
            render_compact_bracket_team_row(
                team_a,
                branding_contexts[team_a],
                f"{seed_a} {team_a}",
                completed_matchup_secondary_text(team_a, completed_winner, score_text),
                favored=team_a == completed_winner,
                completed=True,
                subdued=team_a != completed_winner,
            )
            render_compact_bracket_team_row(
                team_b,
                branding_contexts[team_b],
                f"{seed_b} {team_b}",
                completed_matchup_secondary_text(team_b, completed_winner, score_text),
                favored=team_b == completed_winner,
                completed=True,
                subdued=team_b != completed_winner,
            )
            if score_text:
                st.caption(score_text)
            badges = [story_badge(completed_matchup_badge(matchup, completed_winner, score_margin))]
        else:
            waiting = not is_playable_matchup(team_a, team_b)
            detail_a = "Waiting on prior result" if waiting else bracket_matchup_secondary_text(team_a, summary, team_a_probability)
            detail_b = "Waiting on prior result" if waiting else bracket_matchup_secondary_text(team_b, summary, 1.0 - team_a_probability)
            render_compact_bracket_team_row(
                team_a,
                branding_contexts[team_a],
                f"{seed_a} {team_a}",
                detail_a,
                favored=not waiting and team_a == favorite,
            )
            render_compact_bracket_team_row(
                team_b,
                branding_contexts[team_b],
                f"{seed_b} {team_b}",
                detail_b,
                favored=not waiting and team_b == favorite,
            )
            badges = [story_badge(road_matchup_badge(matchup))]
        st.markdown(" ".join(badges), unsafe_allow_html=True)
        if is_playable_matchup(team_a, team_b) and data is not None:
            preview_row = matchup.copy()
            preview_row["scoring_environment_multiplier"] = config.scoring_environment_multiplier
            render_compact_matchup_preview(preview_row, data)
        elif not is_playable_matchup(team_a, team_b):
            st.caption("Waiting on an earlier result before this matchup is ready.")
        if matchup_config is not None and config_path is not None and is_playable_matchup(team_a, team_b):
            completed_winner = render_record_result_controls(matchup_config, config_path, completed_winner)
            if completed_winner:
                st.success(f"Winner recorded: {completed_winner}")


def bracket_team_line(
    team: str,
    config: CompetitionConfig,
    summary: pd.DataFrame,
    favored: bool,
    probability: float,
) -> str:
    seed = format_seed(config.seeds.get(team))
    title_probability = team_summary_probability(summary, team, "championship_probability")
    if is_placeholder_team(team):
        return (
            "<div style='border-left:4px solid #d1d5db;background:#f9fafb;padding:0.35rem 0.45rem;"
            "margin-bottom:0.3rem;border-radius:6px;'>"
            f"<div style='font-weight:650;color:#6b7280;overflow-wrap:anywhere;'>{team}</div>"
            "<div style='font-size:0.78rem;color:#6b7280;'>Waiting on prior result</div></div>"
        )
    border = "#16a34a" if favored else "#d1d5db"
    background = "#f0fdf4" if favored else "#ffffff"
    return (
        f"<div style='border-left:4px solid {border};background:{background};padding:0.35rem 0.45rem;"
        f"margin-bottom:0.3rem;border-radius:6px;'>"
        f"<div style='font-weight:800;color:#111827;overflow-wrap:anywhere;'>{seed} {team}</div>"
        f"<div style='font-size:0.78rem;color:#4b5563;'>"
        f"Win Probability {probability:.0%} | Title {title_probability:.0%}</div></div>"
    )


def is_placeholder_team(team: object) -> bool:
    return str(team).casefold().startswith("winner of ")


def is_playable_matchup(team_a: object, team_b: object) -> bool:
    return not is_placeholder_team(team_a) and not is_placeholder_team(team_b)


def completed_winner_for_matchup(
    matchup: pd.Series,
    matchup_config: MatchupConfig | None = None,
    config_path: Path | None = None,
) -> str | None:
    if matchup_config is not None and config_path is not None:
        return effective_completed_winner(config_path, matchup_config)
    value = matchup.get("completed_winner")
    if value is None or pd.isna(value) or str(value) == "":
        return None
    return str(value)


def recorded_score_text(config_path: Path | None, matchup: MatchupConfig | None) -> str:
    if config_path is None or matchup is None:
        return ""
    result = recorded_matchup_result(config_path, matchup.matchup_id)
    if matching_recorded_winner(result, matchup.team_a, matchup.team_b) is None:
        return ""
    team_a_score = result.get("team_a_score")
    team_b_score = result.get("team_b_score")
    if team_a_score is None or team_b_score is None:
        return ""
    try:
        return f"Final: {matchup.team_a} {int(team_a_score)}, {matchup.team_b} {int(team_b_score)}"
    except (TypeError, ValueError):
        return ""


def recorded_score_margin(config_path: Path | None, matchup: MatchupConfig | None) -> int | None:
    if config_path is None or matchup is None:
        return None
    result = recorded_matchup_result(config_path, matchup.matchup_id)
    if matching_recorded_winner(result, matchup.team_a, matchup.team_b) is None:
        return None
    try:
        return abs(int(result["team_a_score"]) - int(result["team_b_score"]))
    except (KeyError, TypeError, ValueError):
        return None


def result_bracket_team_line(
    team: str,
    config: CompetitionConfig,
    completed_winner: str,
    score_text: str = "",
) -> str:
    seed = format_seed(config.seeds.get(team))
    won = team == completed_winner
    border = "#16a34a" if won else "#d1d5db"
    background = "#f0fdf4" if won else "#f9fafb"
    text_color = "#111827" if won else "#6b7280"
    weight = "850" if won else "600"
    detail = "Advanced" if won else "Eliminated"
    if score_text:
        detail = f"{detail} | {score_text.removeprefix('Final: ')}"
    return (
        f"<div style='border-left:4px solid {border};background:{background};padding:0.35rem 0.45rem;"
        f"margin-bottom:0.3rem;border-radius:6px;opacity:{'1' if won else '0.72'};'>"
        f"<div style='font-weight:{weight};color:{text_color};overflow-wrap:anywhere;'>{seed} {team}</div>"
        f"<div style='font-size:0.78rem;color:#4b5563;'>{detail}</div></div>"
    )


def bracket_matchup_secondary_text(team: str, summary: pd.DataFrame, probability: float) -> str:
    if is_placeholder_team(team):
        return "Waiting on prior result"
    title_probability = team_summary_probability(summary, team, "championship_probability")
    return f"Win Probability {probability:.0%} | Title {title_probability:.0%}"


def completed_matchup_secondary_text(team: str, completed_winner: str, score_text: str = "") -> str:
    status = "Advanced" if team == completed_winner else "Eliminated"
    if score_text:
        status = f"{status} | {score_text.removeprefix('Final: ')}"
    return status


def completed_matchup_badge(matchup: pd.Series, completed_winner: str, score_margin: int | None = None) -> str:
    favorite = str(matchup["team_a"] if float(matchup.get("team_a_win_probability", 0.5)) >= 0.5 else matchup["team_b"])
    probability = favorite_probability(matchup)
    if completed_winner != favorite:
        return "Upset Complete"
    if score_margin is not None and score_margin >= 5:
        return "Statement Win"
    if score_margin is not None and score_margin <= 1:
        return "Narrow Escape"
    if probability < 0.58:
        return "Survived Scare"
    return "Favorite Advanced"


def road_matchup_badge(matchup: pd.Series) -> str:
    team_a = matchup.get("team_a", "")
    team_b = matchup.get("team_b", "")
    if not is_playable_matchup(team_a, team_b):
        return awaiting_results_badge(matchup)
    probability = favorite_probability(matchup)
    label = matchup_interpretation_label(probability)
    if label in {"Heavy Favorite", "Strong Edge", "Toss-Up"}:
        return label
    if is_upset_watch_matchup(matchup, probability):
        return "Upset Watch"
    return label


def matchup_interpretation_label(win_probability: float | None) -> str:
    if win_probability is None or pd.isna(win_probability):
        return "Unavailable"
    probability = max(float(win_probability), 1.0 - float(win_probability))
    if probability < 0.55:
        return "Toss-Up"
    if probability < 0.62:
        return "Competitive Matchup"
    if probability < 0.70:
        return "Slight Edge"
    if probability < 0.78:
        return "Strong Edge"
    return "Heavy Favorite"


def awaiting_results_badge(matchup: pd.Series) -> str:
    round_name = str(matchup.get("round", "")).casefold()
    if "championship" in round_name or "final" in round_name:
        return "Awaiting Semifinal Winners"
    return "Awaiting Results"


def is_upset_watch_matchup(matchup: pd.Series, probability: float | None = None) -> bool:
    if not is_playable_matchup(matchup.get("team_a", ""), matchup.get("team_b", "")):
        return False
    favorite_probability_value = favorite_probability(matchup) if probability is None else float(probability)
    if favorite_probability_value >= 0.65:
        return False
    upset_likelihood = pd.to_numeric(matchup.get("upset_likelihood", 0.0), errors="coerce")
    if pd.isna(upset_likelihood):
        upset_likelihood = 0.0
    return favorite_probability_value < 0.58 or float(upset_likelihood) >= 0.40


def most_likely_path_story(
    config: CompetitionConfig,
    simulation: pd.DataFrame,
    summary: pd.DataFrame,
) -> str:
    if summary.empty:
        return "The playoff path is still taking shape."
    favorite = summary.sort_values("championship_probability", ascending=False).iloc[0]
    team = str(favorite["team"])
    likely_round = str(favorite.get("expected_advancement_round") or config.bracket_rounds[-1].name)
    roadblock = toughest_projected_path_team(simulation, team)
    if roadblock:
        return f"{team} appears positioned for a deep run, with a projected {likely_round} roadblock against {roadblock}."
    if float(favorite["championship_probability"]) >= 0.45:
        return f"{team} appears positioned for a deep run if the bracket follows the ratings."
    return "The bracket looks volatile, with no single team separating clearly from the field."


def toughest_projected_path_team(simulation: pd.DataFrame, team: str) -> str:
    simulation = unresolved_matchups(simulation)
    rows = simulation[(simulation["team_a"] == team) | (simulation["team_b"] == team)].copy()
    if rows.empty:
        return ""
    rows["edge"] = rows.apply(favorite_edge, axis=1)
    tight = rows.sort_values(["edge", "round"]).iloc[0]
    return str(tight["team_b"] if tight["team_a"] == team else tight["team_a"])


def roadblock_cards(
    config: CompetitionConfig,
    simulation: pd.DataFrame,
    summary: pd.DataFrame,
) -> list[dict[str, str]]:
    cards = []
    upset = highest_upset_risk_matchup(simulation)
    if upset is not None:
        cards.append(
            {
                "label": "Potential Upset Zone",
                "headline": f"{upset['team_a']} vs {upset['team_b']}",
                "body": "Potential semifinal upset risk" if "semi" in str(upset["round"]).lower() else "Lower-seed danger is highest here.",
                "detail": f"Upset likelihood {float(upset['upset_likelihood']):.1%}",
            }
        )
    dark_horse = dark_horse_team(summary)
    if dark_horse is not None:
        cards.append(
            {
                "label": "Most Dangerous Lower Seed",
                "headline": str(dark_horse["team"]),
                "body": "This team has the best lower-seed championship path.",
                "detail": f"Seed {format_seed(dark_horse.get('seed'))} | Title chance {float(dark_horse['championship_probability']):.1%}",
            }
        )
    tough = toughest_projected_path_card(config, simulation, summary)
    if tough is not None:
        cards.append(tough)
    return cards[:3]


def toughest_projected_path_card(
    config: CompetitionConfig,
    simulation: pd.DataFrame,
    summary: pd.DataFrame,
) -> dict[str, str] | None:
    del config
    simulation = unresolved_matchups(simulation)
    if summary.empty or simulation.empty:
        return None
    team_rows = []
    for team in summary["team"].astype(str):
        path_rows = simulation[(simulation["team_a"] == team) | (simulation["team_b"] == team)].copy()
        if path_rows.empty:
            continue
        path_rows["edge"] = path_rows.apply(favorite_edge, axis=1)
        team_rows.append({"team": team, "average_edge": float(path_rows["edge"].mean()), "games": len(path_rows)})
    if not team_rows:
        return None
    path = pd.DataFrame(team_rows).sort_values(["average_edge", "games", "team"], ascending=[True, False, True]).iloc[0]
    return {
        "label": "Toughest Projected Path",
        "headline": str(path["team"]),
        "body": "This path has the narrowest projected margins from the configured matchups.",
        "detail": f"Average favorite edge {float(path['average_edge']):.1%}",
    }


def championship_favorite_cards(summary: pd.DataFrame) -> list[dict[str, str]]:
    if summary.empty:
        return []
    ranked = summary.copy()
    ranked["championship_probability"] = pd.to_numeric(
        ranked["championship_probability"],
        errors="coerce",
    )
    ranked = ranked.dropna(subset=["championship_probability"]).sort_values(
        "championship_probability",
        ascending=False,
    )
    cards = []
    for _, row in ranked.head(3).iterrows():
        finalist_probability = (
            float(row["finalist_probability"])
            if pd.notna(row.get("finalist_probability"))
            else highest_round_advancement_probability(row.get("round_advancement_probabilities"))
        )
        cards.append(
            {
                "team": str(row["team"]),
                "seed": format_seed(row.get("seed")),
                "championship_probability": f"{float(row['championship_probability']):.1%}",
                "deep_run_probability": f"{finalist_probability:.1%}",
                "bar_width": f"{max(3, min(100, float(row['championship_probability']) * 100)):.0f}%",
            }
        )
    return cards


def render_championship_favorite_card(card: dict[str, str]) -> None:
    with st.container(border=True):
        st.markdown(f"**{card['seed']} {card['team']}**")
        st.caption(f"Championship odds: {card['championship_probability']}")
        st.caption(f"Reach championship game: {card['deep_run_probability']}")
        st.markdown(
            f"""
            <div style="height:0.55rem;background:#e5e7eb;border-radius:999px;overflow:hidden;margin-top:0.35rem;">
              <div style="height:100%;width:{card['bar_width']};background:#2563eb;"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def team_summary_probability(summary: pd.DataFrame, team: str, column: str) -> float:
    if summary.empty or column not in summary.columns:
        return 0.0
    matches = summary[summary["team"].astype(str) == team]
    if matches.empty:
        return 0.0
    value = pd.to_numeric(matches.iloc[0][column], errors="coerce")
    return 0.0 if pd.isna(value) else float(value)


def highest_round_advancement_probability(value: object) -> float:
    probabilities = parse_round_advancement(value)
    if not probabilities:
        return 0.0
    return max(probabilities.values())


def render_competition_visuals(summary: pd.DataFrame) -> None:
    if summary.empty:
        return
    st.subheader("Simulation Snapshot")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Championship Probability**")
        st.altair_chart(championship_probability_chart(summary), use_container_width=True)
    with col2:
        st.markdown("**Advancement Probability**")
        st.altair_chart(advancement_probability_chart(summary), use_container_width=True)


def championship_probability_chart(summary: pd.DataFrame) -> alt.Chart:
    chart_data = summary.copy()
    chart_data["championship_probability"] = pd.to_numeric(
        chart_data["championship_probability"],
        errors="coerce",
    )
    chart_data = chart_data.dropna(subset=["championship_probability"]).sort_values(
        "championship_probability",
        ascending=False,
    )
    return (
        alt.Chart(chart_data.head(12))
        .mark_bar(color="#2563eb", cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
        .encode(
            x=alt.X("championship_probability:Q", title="Championship Probability", axis=alt.Axis(format="%")),
            y=alt.Y("team:N", sort=list(chart_data.head(12)["team"]), title=None),
            tooltip=[
                alt.Tooltip("team:N", title="Team"),
                alt.Tooltip("championship_probability:Q", title="Title Probability", format=".1%"),
            ],
        )
        .properties(height=280)
    )


def advancement_probability_chart(summary: pd.DataFrame) -> alt.Chart:
    rows = []
    for _, team in summary.iterrows():
        for round_name, probability in parse_round_advancement(team.get("round_advancement_probabilities")).items():
            rows.append({"team": team["team"], "round": round_name, "probability": probability})
    chart_data = pd.DataFrame(rows)
    if chart_data.empty:
        chart_data = pd.DataFrame([{"team": "Unavailable", "round": "Unavailable", "probability": 0.0}])
    return (
        alt.Chart(chart_data)
        .mark_bar()
        .encode(
            x=alt.X("probability:Q", title="Advancement Probability", axis=alt.Axis(format="%")),
            y=alt.Y("team:N", sort="-x", title=None),
            color=alt.Color("round:N", title="Round"),
            tooltip=[
                alt.Tooltip("team:N", title="Team"),
                alt.Tooltip("round:N", title="Round"),
                alt.Tooltip("probability:Q", title="Probability", format=".1%"),
            ],
        )
        .properties(height=280)
    )


def render_current_round_matchups(
    config: CompetitionConfig,
    simulation: pd.DataFrame,
    config_path: Path,
    data: dict[str, pd.DataFrame],
) -> None:
    current_round = first_unresolved_round(config)
    st.subheader("Current Round Summary")
    if current_round is None:
        champion = competition_champion(config)
        if champion:
            st.success(f"Bracket complete. Champion: {champion}")
        else:
            st.info("No unresolved matchup round is available in this config.")
        return
    st.caption("Use Road to the Championship to preview matchups and record results.")

    matchups = current_round.matchups
    columns = st.columns(min(2, len(matchups)))
    for index, matchup_config in enumerate(matchups):
        matchup = matchup_simulation_row(simulation, current_round.name, matchup_config)
        with columns[index % len(columns)]:
            render_matchup_preview_card(matchup)


def matchup_simulation_row(
    simulation: pd.DataFrame,
    round_name: str,
    matchup: MatchupConfig,
) -> pd.Series:
    if not simulation.empty and "matchup_id" in simulation.columns:
        matches = simulation[
            (simulation["round"].astype(str) == round_name)
            & (simulation["matchup_id"].astype(str) == matchup.matchup_id)
        ]
        if not matches.empty and (
            str(matches.iloc[0]["team_a"]), str(matches.iloc[0]["team_b"])
        ) == (matchup.team_a, matchup.team_b):
            row = matches.iloc[0].copy()
            row["completed_winner"] = matchup.completed_winner
            row["expected_winner"] = matchup.completed_winner or (
                matchup.team_a if float(row["team_a_win_probability"]) >= 0.5 else matchup.team_b
            )
            return row
    return pd.Series(
        {
            "round": round_name,
            "matchup_id": matchup.matchup_id,
            "team_a": matchup.team_a,
            "team_b": matchup.team_b,
            "team_a_win_probability": 0.5,
            "team_b_win_probability": 0.5,
            "expected_winner": matchup.completed_winner or matchup.team_a,
            "completed_winner": matchup.completed_winner,
            "upset_likelihood": 0.5,
            "note": "Run the simulation to update this matchup preview."
            if is_playable_matchup(matchup.team_a, matchup.team_b)
            else "Waiting on an earlier result before this matchup is ready.",
        }
    )


def render_matchup_preview_card(
    matchup: pd.Series,
    matchup_config: MatchupConfig | None = None,
    config_path: Path | None = None,
    data: dict[str, pd.DataFrame] | None = None,
) -> None:
    favorite = str(matchup["team_a"] if float(matchup.get("team_a_win_probability", 0.5)) >= 0.5 else matchup["team_b"])
    probability = favorite_probability(matchup)
    interpretation = road_matchup_badge(matchup)
    upset_watch = interpretation == "Upset Watch"
    branding_contexts = tournament_matchup_branding_context(str(matchup["team_a"]), str(matchup["team_b"]))
    completed_winner = (
        effective_completed_winner(config_path, matchup_config)
        if config_path is not None and matchup_config is not None
        else matchup.get("completed_winner")
    )
    with st.container(border=True):
        branding_cols = st.columns(2)
        with branding_cols[0]:
            render_tournament_branding_header(
                str(matchup["team_a"]),
                branding_contexts[str(matchup["team_a"])],
                favored=str(matchup["team_a"]) == favorite,
                compact=True,
            )
        with branding_cols[1]:
            render_tournament_branding_header(
                str(matchup["team_b"]),
                branding_contexts[str(matchup["team_b"])],
                favored=str(matchup["team_b"]) == favorite,
                compact=True,
            )
        st.markdown(f"**{matchup['team_a']} vs {matchup['team_b']}**")
        st.caption(f"{matchup['round']} | {matchup['matchup_id']}")
        cols = st.columns(2)
        cols[0].metric("Favorite", favorite)
        cols[1].metric("Win Probability", f"{probability:.1%}")
        st.markdown(
            story_badge(interpretation),
            unsafe_allow_html=True,
        )
        st.caption(matchup_outlook_sentence(matchup, probability, upset_watch))
        if str(matchup.get("note", "")):
            st.warning(str(matchup["note"]))
        if data is not None and is_playable_matchup(matchup["team_a"], matchup["team_b"]):
            render_compact_matchup_preview(matchup, data)
        if matchup_config is not None and config_path is not None:
            completed_winner = render_record_result_controls(matchup_config, config_path, completed_winner)
        if completed_winner:
            st.success(f"Winner recorded: {completed_winner}")


def render_compact_matchup_preview(matchup: pd.Series, data: dict[str, pd.DataFrame]) -> None:
    team_a = str(matchup["team_a"])
    team_b = str(matchup["team_b"])
    with st.expander("Preview Matchup", expanded=False):
        branding_contexts = tournament_matchup_branding_context(team_a, team_b)
        multiplier = float(matchup.get("scoring_environment_multiplier", 1.0))
        preview = (
            tournament_matchup_preview_data(team_a, team_b, data, scoring_environment_multiplier=multiplier)
            if multiplier != 1.0 else tournament_matchup_preview_data(team_a, team_b, data)
        )
        if preview.get("unavailable"):
            st.info(str(preview["unavailable"]))
            return
        st.markdown(story_badge(preview["interpretation_label"]), unsafe_allow_html=True)
        branding_cols = st.columns(2)
        with branding_cols[0]:
            render_compact_bracket_team_row(
                team_a,
                branding_contexts[team_a],
                team_a,
                f"Win Probability {float(preview['team_a_probability']):.1%} | Projected goals {preview['team_a_score']}",
                favored=preview["favorite"] == team_a,
            )
        with branding_cols[1]:
            render_compact_bracket_team_row(
                team_b,
                branding_contexts[team_b],
                team_b,
                f"Win Probability {float(preview['team_b_probability']):.1%} | Projected goals {preview['team_b_score']}",
                favored=preview["favorite"] == team_b,
            )
        st.caption(f"Favorite: {preview['favorite']}")
        st.markdown("**What the Model Sees**")
        for observation in preview["observations"]:
            st.caption(observation)
        st.markdown("**Keys to the Game**")
        for key in preview["keys"]:
            st.caption(key)


def tournament_matchup_preview_data(
    team_a: str,
    team_b: str,
    data: dict[str, pd.DataFrame],
    *,
    scoring_environment_multiplier: float = 1.0,
) -> dict[str, object]:
    try:
        ratings = data.get("ratings", pd.DataFrame())
        team_games = data.get("team_games", pd.DataFrame())
        sos = data.get("sos", pd.DataFrame())
        power_ratings = data.get("power_ratings", pd.DataFrame())
        trends = data.get("trends", pd.DataFrame())
        if ratings.empty or team_games.empty or power_ratings.empty:
            return {"unavailable": "Matchup preview needs current ratings, team games, and Power Rating data."}
        prediction = dashboard.build_matchup_prediction(team_a, team_b, ratings, team_games, sos, power_ratings)
        if scoring_environment_multiplier == 1.0:
            power_context = dashboard.matchup_power_context(team_a, team_b, power_ratings)
        else:
            power_context = dashboard.matchup_power_context(
                team_a, team_b, power_ratings,
                scoring_environment_multiplier=scoring_environment_multiplier,
            )
        if hasattr(dashboard, "game_preview_data"):
            preview = dashboard.game_preview_data(team_a, team_b, prediction, power_context, power_ratings, trends, sos)
            favorite_probability = max(float(power_context["team_a_probability"]), float(power_context["team_b_probability"]))
            return {
                "favorite": preview["favorite"],
                "team_a_probability": float(power_context["team_a_probability"]),
                "team_b_probability": float(power_context["team_b_probability"]),
                "team_a_score": preview["team_a_score"],
                "team_b_score": preview["team_b_score"],
                "interpretation_label": matchup_interpretation_label(favorite_probability),
                "game_style": preview["game_style"],
                "observations": list(preview["observations"])[:3],
                "keys": list(preview["keys"])[:3],
            }
        team_a_probability = float(power_context["team_a_probability"])
        team_b_probability = float(power_context["team_b_probability"])
        favorite_probability = max(team_a_probability, team_b_probability)
        return {
            "favorite": str(power_context["predicted_winner"]),
            "team_a_probability": team_a_probability,
            "team_b_probability": team_b_probability,
            "team_a_score": f"{float(getattr(prediction, 'projected_team_a_goals', 0.0) or 0.0):.1f}",
            "team_b_score": f"{float(getattr(prediction, 'projected_team_b_goals', 0.0) or 0.0):.1f}",
            "interpretation_label": matchup_interpretation_label(favorite_probability),
            "game_style": "Tight Contest" if favorite_probability < 0.55 else "Bracket Matchup",
            "observations": ["The model leans on current Power Rating, recent form, and schedule context."],
            "keys": ["Can the underdog keep the game tight early?", "Can the favorite turn its edge into separation?"],
        }
    except Exception as exc:
        return {"unavailable": f"Matchup preview is unavailable for this pairing: {exc}"}


def render_record_result_controls(
    matchup: MatchupConfig,
    config_path: Path,
    completed_winner: object,
) -> object:
    with st.expander("Record Result", expanded=False):
        st.caption("Recording a winner advances the bracket and refreshes the projected paths.")
        winner_options = [matchup.team_a, matchup.team_b]
        default_index = winner_options.index(completed_winner) if completed_winner in winner_options else 0
        winner = st.selectbox(
            "Winner",
            winner_options,
            index=default_index,
            key=matchup_widget_key("winner", config_path, matchup.matchup_id),
        )
        score_cols = st.columns(2)
        team_a_score = score_cols[0].number_input(
            f"{matchup.team_a} optional score",
            min_value=0,
            max_value=99,
            value=0,
            step=1,
            key=matchup_widget_key("score_a", config_path, matchup.matchup_id),
        )
        team_b_score = score_cols[1].number_input(
            f"{matchup.team_b} optional score",
            min_value=0,
            max_value=99,
            value=0,
            step=1,
            key=matchup_widget_key("score_b", config_path, matchup.matchup_id),
        )
        col1, col2 = st.columns(2)
        if col1.button("Save Result", key=matchup_widget_key("save_winner", config_path, matchup.matchup_id)):
            try:
                record_matchup_winner(
                    config_path,
                    matchup,
                    str(winner),
                    team_a_score=int(team_a_score),
                    team_b_score=int(team_b_score),
                )
                st.success("Result saved. Refreshing projections.")
                request_page_rerun()
                return winner
            except ValueError as exc:
                st.error(str(exc))
        if completed_winner and col2.button("Clear Result", key=matchup_widget_key("clear_winner", config_path, matchup.matchup_id)):
            clear_matchup_winner(config_path, matchup.matchup_id)
            st.success("Recorded winner cleared. Refreshing projections.")
            request_page_rerun()
            return None
    return completed_winner


def request_page_rerun() -> None:
    rerun = getattr(st, "rerun", None)
    if callable(rerun):
        rerun()


def matchup_outlook_sentence(matchup: pd.Series, probability: float, upset_watch: bool) -> str:
    if pd.notna(matchup.get("completed_winner")) and str(matchup["completed_winner"]):
        return f"{matchup['completed_winner']} is already recorded as the winner."
    if upset_watch:
        return "The favorite has the edge, but the matchup leaves room for a lower-seed push."
    if probability >= 0.7:
        return "The favorite has a clear path if the game follows the ratings."
    return "This profiles as a competitive playoff matchup."


def first_unresolved_round(config: CompetitionConfig):
    for bracket_round in config.bracket_rounds:
        if any(not matchup.completed_winner for matchup in bracket_round.matchups):
            return bracket_round
    return None


def highest_upset_risk_matchup(simulation: pd.DataFrame) -> pd.Series | None:
    simulation = unresolved_matchups(simulation)
    if simulation.empty or "upset_likelihood" not in simulation:
        return None
    candidates = simulation.copy()
    candidates["upset_likelihood"] = pd.to_numeric(candidates["upset_likelihood"], errors="coerce")
    candidates = candidates.dropna(subset=["upset_likelihood"])
    if candidates.empty:
        return None
    return candidates.sort_values(["upset_likelihood", "round"], ascending=[False, True]).iloc[0]


def strongest_favorite_matchup(simulation: pd.DataFrame) -> pd.Series | None:
    simulation = unresolved_matchups(simulation)
    if simulation.empty:
        return None
    candidates = simulation.copy()
    candidates["favorite_probability"] = candidates.apply(favorite_probability, axis=1)
    return candidates.sort_values(["favorite_probability", "round"], ascending=[False, True]).iloc[0]


def tightest_projected_matchup(simulation: pd.DataFrame) -> pd.Series | None:
    simulation = unresolved_matchups(simulation)
    if simulation.empty:
        return None
    candidates = simulation.copy()
    candidates["favorite_edge"] = candidates.apply(favorite_edge, axis=1)
    return candidates.sort_values(["favorite_edge", "round"], ascending=[True, True]).iloc[0]


def favorite_probability(matchup: pd.Series) -> float:
    team_a_probability = float(matchup.get("team_a_win_probability", 0.5))
    return max(team_a_probability, 1.0 - team_a_probability)


def unresolved_matchups(simulation: pd.DataFrame) -> pd.DataFrame:
    if "completed_winner" not in simulation.columns:
        return simulation
    return simulation[simulation["completed_winner"].fillna("").astype(str).eq("")]


def favorite_edge(matchup: pd.Series) -> float:
    return abs(float(matchup.get("team_a_win_probability", 0.5)) - 0.5)


def most_likely_finalists(summary: pd.DataFrame) -> list[str]:
    if summary.empty or "most_likely_finalist" not in summary:
        return []
    finalists = summary[summary["most_likely_finalist"].astype(bool)]["team"].astype(str).tolist()
    if finalists:
        return finalists[:2]
    return summary.sort_values("championship_probability", ascending=False)["team"].astype(str).head(2).tolist()


def dark_horse_team(summary: pd.DataFrame) -> pd.Series | None:
    if summary.empty:
        return None
    candidates = summary.copy()
    candidates["seed"] = pd.to_numeric(candidates["seed"], errors="coerce")
    candidates["championship_probability"] = pd.to_numeric(
        candidates["championship_probability"],
        errors="coerce",
    )
    candidates = candidates[(candidates["seed"] >= 3) & (candidates["championship_probability"] > 0)]
    if candidates.empty:
        return None
    return candidates.sort_values(["championship_probability", "seed"], ascending=[False, False]).iloc[0]


def parse_round_advancement(value: object) -> dict[str, float]:
    output: dict[str, float] = {}
    for part in str(value or "").split(";"):
        if ":" not in part:
            continue
        round_name, probability = part.split(":", 1)
        text = probability.strip().removesuffix("%")
        try:
            output[round_name.strip()] = float(text) / 100.0
        except ValueError:
            continue
    return output


def format_seed(value: object) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"#{int(value)}"


def prediction_edge_label(win_probability: float | None) -> str:
    shared_helper = getattr(dashboard, "prediction_edge_label", None)
    if callable(shared_helper):
        return str(shared_helper(win_probability))
    if win_probability is None or pd.isna(win_probability):
        return "Unavailable"
    probability = max(float(win_probability), 1.0 - float(win_probability))
    if probability < 0.55:
        return "Toss-up"
    if probability < 0.65:
        return "Slight Edge"
    if probability < 0.75:
        return "Solid Favorite"
    return "Strong Favorite"


def edge_badge(label: object) -> str:
    shared_helper = getattr(dashboard, "edge_badge", None)
    if callable(shared_helper):
        return str(shared_helper(label))
    value = str(label or "Unavailable")
    tones = {
        "Toss-up": ("#374151", "#f3f4f6"),
        "Slight Edge": ("#92400e", "#fef3c7"),
        "Solid Favorite": ("#075985", "#e0f2fe"),
        "Strong Favorite": ("#166534", "#dcfce7"),
        "Unavailable": ("#4b5563", "#f3f4f6"),
    }
    color, background = tones.get(value, tones["Unavailable"])
    return metric_badge(value, color=color, background=background)


def story_badge(label: object) -> str:
    shared_helper = getattr(dashboard, "story_badge", None)
    if callable(shared_helper):
        return str(shared_helper(label))
    value = str(label or "Unavailable")
    tones = {
        "Upset Watch": ("#92400e", "#fef3c7"),
        "Strong Edge": ("#166534", "#dcfce7"),
        "Competitive Matchup": ("#075985", "#e0f2fe"),
        "Slight Edge": ("#92400e", "#fef3c7"),
        "Heavy Favorite": ("#14532d", "#bbf7d0"),
        "Toss-Up": ("#374151", "#f3f4f6"),
        "Awaiting Results": ("#4b5563", "#f3f4f6"),
        "Awaiting Semifinal Winners": ("#4b5563", "#f3f4f6"),
        "Anything Can Happen": ("#92400e", "#fef3c7"),
        "Unavailable": ("#4b5563", "#f3f4f6"),
    }
    color, background = tones.get(value, ("#374151", "#f3f4f6"))
    return metric_badge(value, color=color, background=background)


def metric_badge(label: str, *, color: str, background: str) -> str:
    return (
        f"<span style='display:inline-block;padding:0.18rem 0.55rem;"
        f"border-radius:999px;font-size:0.82rem;font-weight:650;"
        f"color:{color};background:{background};margin-right:0.25rem;'>{label}</span>"
    )


if __name__ == "__main__":
    main()
