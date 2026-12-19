"""Age-group boundaries for storage, verified inputs, and CLI operations."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

import pandas as pd


AGE_GROUPS = {"u12": "U12 Boys", "u14": "U14 Boys"}


def apply_league_scope(parser: argparse.ArgumentParser, args: argparse.Namespace) -> str:
    """Preserve existing U12 paths; route every U14 data path to its own namespace.

    U14 paths intentionally cannot be overridden to arbitrary files. Canonical
    input is the explicit read-only exception. This prevents a partial set of
    custom CLI output flags from accidentally writing into U12.
    """
    age_group = AGE_GROUPS[args.age_group]
    scoped_config = {
        "config": "config/discovered_sources_u14.yml",
        "team_aliases": "config/team_aliases_u14.yml",
        "season_manifest_dir": "config/seasons/u14",
        "history_dir": "data/history/u14",
        "discovered_config_output": "config/discovered_sources_u14.yml",
        "branding_sources_input": "config/discovered_sources_u14.yml",
    }
    for name, value in vars(args).items():
        default = parser.get_default(name)
        target = scoped_config.get(name)
        if isinstance(default, str) and default.startswith("data/processed/"):
            target = str(Path("data/processed/u14") / Path(default).name)
        if target is None:
            continue
        if args.age_group == "u14":
            if value not in (default, target):
                parser.error(f"--{name.replace('_', '-')} is fixed to {target} for U14 isolation.")
            target_path = Path(target)
            if target_path.resolve() != Path.cwd().resolve() / target_path:
                parser.error(f"Refusing redirected U14 path: {target}.")
            setattr(args, name, target)
        else:
            # Legacy U12 callers may customize their own paths, but not use
            # one of the U14 namespace paths accidentally.
            resolved = Path(value).resolve()
            u14_roots = ("data/processed/u14", "data/history/u14", "config/seasons/u14")
            if resolved == Path(target).resolve() or any(
                resolved.is_relative_to(Path(root).resolve()) for root in u14_roots
            ):
                parser.error(f"Use --age-group u14 for U14 path: {value}.")
    return age_group


def require_age_group(games: pd.DataFrame, age_group: str) -> None:
    """Reject mixed/mislabeled canonical inputs instead of silently filtering."""
    if "division" not in games or not games["division"].eq(age_group).all():
        raise ValueError(f"Expected canonical games for {age_group} only.")
    wrong = r"\b(?:u14|14u|girls?)\b" if age_group == "U12 Boys" else r"\b(?:u12|12u|u10|10u|girls?)\b"
    for column in ("home_team", "away_team"):
        if games[column].astype(str).str.contains(wrong, case=False, regex=True).any():
            raise ValueError(f"Team names contain a different age group from {age_group}.")
