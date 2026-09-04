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


def generate_context_aware_hash(args) -> str:
    """
    Builds a hash using only the parameters that physically affect the current run.
    """
    # Universal parameters (always active)
    hash_dict = {
        "N": args.N,
        "L": args.L,
        "dt": args.dt,
        "stokes": args.stokes,
        "scheme": args.scheme,
        "scenario": args.scenario,
        "shape_type": args.shape_type,
    }

    # Base shape dependencies
    hash_dict["n"] = getattr(args, "n", 2.0)

    if args.shape_type == "ellipsoid":
        hash_dict["aspect_ratio"] = getattr(args, "aspect_ratio", 1.0)
    elif args.shape_type == "lobe":
        hash_dict["n_lobs"] = getattr(args, "n_lobs", 3)
        hash_dict["A_lobs"] = getattr(args, "A_lobs", 0.1)

    # Scheme dependencies
    if args.scheme == "prescribed":
        hash_dict["prescribed_v"] = args.prescribed_v
    elif args.scheme == "inertial":
        hash_dict["mass"] = args.mass
        hash_dict["target_load"] = args.target_load
    elif args.scheme == "load_control":
        hash_dict["target_load"] = args.target_load

    # Scenario dependencies
    if args.scenario == "adhesion":
        hash_dict["initial_gap"] = getattr(args, "initial_gap", 0.1)

    if args.scenario in ("tribology", "steady_sliding", "impact"):
        hash_dict["beta_sliding"] = args.beta_sliding

    if args.scenario == "leidenfrost":
        hash_dict["thermal_factor"] = args.thermal_factor
        hash_dict["beta_sliding"] = args.beta_sliding

    # Shape/Pattern dependencies
    if getattr(args, "add_roughness", False):
        hash_dict["roughness_amp"] = args.roughness_amp

    if getattr(args, "pattern_enable", False):
        hash_dict["pattern_type"] = args.pattern_type
        hash_dict["pattern_amp"] = args.pattern_amp
        hash_dict["pattern_width"] = args.pattern_width
        hash_dict["wavelength"] = args.wavelength
        hash_dict["start_x"] = args.start_x
        hash_dict["phase_shift"] = getattr(args, "phase_shift", 0.0)
        hash_dict["angle"] = getattr(args, "angle", 0.0)  # For future pattern types
        hash_dict["n_spiral"] = getattr(args, "n_spiral", 1)  # For spiral patterns

    # Serialize deterministically and hash
    encoded_params = json.dumps(hash_dict, sort_keys=True).encode("utf-8")
    return hashlib.md5(encoded_params).hexdigest()[:8]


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
    """Builds a unique hierarchical output directory using a context-aware config hash."""

    # Generate the 6-character hash using the strict physical context
    short_hash = generate_context_aware_hash(args)[:6]

    # Construct a safe, bounded path
    folder_name = f"run_{short_hash}"
    run_dir = os.path.join(args.base_dir, args.scenario, folder_name)

    os.makedirs(run_dir, exist_ok=True)
    return run_dir
