import argparse
import hashlib
import json
import os
from dataclasses import fields
from enum import Enum

from config import (
    GridConfig,
    PatternConfig,
    PhysicsConfig,
    ShapeConfig,
    SimulationConfig,
)


def _add_dataclass_args(parser: argparse.ArgumentParser, config_class):
    """Dynamically adds arguments to the parser based on a dataclass scheme."""
    group = parser.add_argument_group(config_class.__name__)
    existing_args = {act.dest for act in parser._actions}

    for f in fields(config_class):
        if f.name in existing_args:
            continue  # Prevent crash if field names overlap (e.g., 'dt')

        arg_name = f"--{f.name}"

        if isinstance(f.type, type) and issubclass(f.type, Enum):
            # Extract enum values to strings for cleaner CLI help and parsing
            group.add_argument(
                arg_name,
                type=str,
                default=f.default.value,
                choices=[e.value for e in f.type],
                help=f"Enum: {f.type.__name__}",
            )
        elif f.type is bool:
            # Argparse doesn't handle boolean casting well natively
            group.add_argument(
                arg_name,
                type=lambda x: str(x).lower() in ["true", "1", "y", "yes"],
                default=f.default,
            )
        else:
            group.add_argument(arg_name, type=f.type, default=f.default)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="3D EHL Solver")

    # Base arguments not tied to dataclasses
    parser.add_argument(
        "--scenario",
        type=str,
        required=True,
        choices=["impact", "tribology", "leidenfrost", "adhesion", "steady_sliding"],
    )
    parser.add_argument("--base_dir", type=str, default="results")
    parser.add_argument("--profile", action="store_true", help="Enable profiling")
    parser.add_argument(
        "--profile_dir",
        type=str,
        default="./profile_data",
        help="Directory to save profiling data",
    )

    # Dynamically ingest all configurations
    _add_dataclass_args(parser, GridConfig)
    _add_dataclass_args(parser, PhysicsConfig)
    _add_dataclass_args(parser, ShapeConfig)
    _add_dataclass_args(parser, PatternConfig)
    _add_dataclass_args(parser, SimulationConfig)

    return parser


def build_config(args, config_class):
    """Instantiates a dataclass from parsed arguments."""
    kwargs = {}
    for f in fields(config_class):
        val = getattr(args, f.name)
        if isinstance(f.type, type) and issubclass(f.type, Enum):
            kwargs[f.name] = f.type(val)  # Reconstruct Enum from string
        else:
            kwargs[f.name] = val
    return config_class(**kwargs)


def setup_run_env(args) -> str:
    """Builds a unique hierarchical output directory using a config hash."""

    # Exclude execution and IO parameters that do not alter
    #  the physical or spatial state
    excluded_keys = {
        "NT_ini",
        "NT_total",
        "chunk_size",
        "max_iter",
        "grid_save_interval",
        "base_dir",
        "profile",
        "profile_dir",
        "scenario",
    }

    filtered_config = {}

    # Dynamically scan all configuration dataclasses
    for config_class in [
        GridConfig,
        PhysicsConfig,
        ShapeConfig,
        PatternConfig,
        SimulationConfig,
    ]:
        for f in fields(config_class):
            if f.name in excluded_keys:
                continue

            if hasattr(args, f.name):
                val = getattr(args, f.name)

                # Argparse stores Enums as strings; extract the default value for comparison
                default_val = (
                    f.default.value if isinstance(f.default, Enum) else f.default
                )

                # If a new parameter is added to config.py with a default value, old commands
                # will implicitly use it, exclude it, and yield the exact same hash as before.
                if val != default_val:
                    filtered_config[f.name] = val

    # Generate a 6-character hash of the active configuration
    config_str = json.dumps(filtered_config, sort_keys=True)
    short_hash = hashlib.md5(config_str.encode("utf-8")).hexdigest()[:6]

    # Construct a safe, bounded path
    folder_name = f"run_{short_hash}"
    run_dir = os.path.join(args.base_dir, args.scenario, folder_name)

    os.makedirs(run_dir, exist_ok=True)
    return run_dir
