import argparse
import hashlib
import json
import os
import typing
from dataclasses import fields
from enum import Enum

from config import (
    GridConfig,
    PatternConfig,
    PhysicsConfig,
    ShapeConfig,
    SimulationConfig,
)

# Curated result-affecting fields per shape/pattern. When adding a shape or
# pattern, register its fields here (an empty entry is valid, e.g. "none")
# so different geometries land in different run directories. Deliberately
# explicit rather than derived from the dataclasses: new fields must not
# pollute legacy run hashes.
SHAPE_HASH_DEPS = {
    "flat": [],
    "axisymmetric": ["n"],
    "ellipsoid": ["n", "aspect_ratio"],
    "lobe": ["n", "aspect_ratio", "n_lobs", "A_lobs"],
}

PATTERN_HASH_DEPS = {
    "none": [],
    "gaussian_defect": ["pattern_amp", "pattern_width", "start_x"],
    "ring_defect": ["pattern_amp", "pattern_width", "ring_radius"],
    "wavy_ridge": ["pattern_amp", "wavelength", "phase_shift", "start_x"],
    "chevron": ["pattern_amp", "pattern_width", "wavelength", "angle"],
    "spiral": ["pattern_amp", "pattern_width", "wavelength", "n_spiral"],
    "zernike_slider": ["zernike_radius", "zernike_max_amp", "zernike_coeffs"],
}


def generate_context_aware_hash(args) -> str:
    """
    Builds a hash using a dependency map to prevent future parameters
    from polluting legacy hashes.
    """
    hash_dict = {
        "N": args.N,
        "L": args.L,
        "dt": args.dt,
        "stokes": args.stokes,
        "scheme": args.scheme,
        "scenario": args.scenario,
        "shape_type": args.shape_type,
    }

    # Scheme Dependencies
    SCHEME_DEPS = {
        "prescribed": ["prescribed_v"],
        "inertial": ["mass", "target_load"],
        "load_control": ["target_load"],
    }
    for field in SCHEME_DEPS.get(args.scheme, []):
        hash_dict[field] = getattr(args, field)

    # Scenario Dependencies
    SCENARIO_DEPS = {
        "adhesion": ["initial_gap"],
        "tribology": ["beta_sliding"],
        "steady_sliding": ["beta_sliding"],
        "impact": ["beta_sliding"],
        "leidenfrost": ["thermal_factor", "beta_sliding"],
    }
    for field in SCENARIO_DEPS.get(args.scenario, []):
        hash_dict[field] = getattr(args, field)

    # Shape Dependencies
    for field in SHAPE_HASH_DEPS.get(args.shape_type, []):
        hash_dict[field] = getattr(args, field)

    if getattr(args, "add_roughness", False):
        hash_dict["roughness_amp"] = args.roughness_amp
        # Non-default seeds generate a different roughness realization.
        if getattr(args, "seed", 42) != 42:
            hash_dict["seed"] = args.seed

    # initial_gap sets the startup ramp for every scenario, not just adhesion;
    # keep the key conditional so default-config legacy hashes are unchanged.
    if getattr(args, "initial_gap", 1.0) != 1.0:
        hash_dict["initial_gap"] = args.initial_gap

    # cavitation Dependency
    if getattr(args, "use_cavitation", False):
        hash_dict["use_cavitation"] = True

    # Pattern Dependencies
    if getattr(args, "pattern_enable", False):
        hash_dict["pattern_type"] = args.pattern_type

        for field in PATTERN_HASH_DEPS.get(args.pattern_type, []):
            hash_dict[field] = getattr(args, field)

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
        elif typing.get_origin(f.type) is tuple or f.type is tuple:
            # Tuple fields (e.g. zernike_coeffs): parse comma-separated
            # floats. The generic type=f.type path below would call
            # tuple(str) and explode the string into single characters
            group.add_argument(
                arg_name,
                type=lambda s: tuple(float(t) for t in s.split(",")),
                default=f.default,
            )
        elif type(None) in typing.get_args(f.type):
            # Optional[X] fields: parse as X; the None default carries the
            # "unspecified -> adaptive/default behavior" semantics
            args = [a for a in typing.get_args(f.type) if a is not type(None)]
            group.add_argument(arg_name, type=args[0], default=f.default)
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
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing data.h5/config.txt in the run directory",
    )
    parser.add_argument("--profile", action="store_true", help="Enable profiling")
    parser.add_argument(
        "--profile_dir",
        type=str,
        default="./profile_data",
        help="Directory to save profiling data",
    )
    parser.add_argument(
        "--debug_nans",
        type=lambda x: str(x).lower() in ["true", "1", "y", "yes"],
        default=False,
        help="Enable the jax_debug_nans NaN trap (result-neutral)",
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


def validate_execution_config(
    grid_cfg: GridConfig,
    shape_cfg: ShapeConfig,
    pattern_cfg: PatternConfig,
    sim_cfg: SimulationConfig,
) -> None:
    """Cross-field invariants that must hold before a simulation is launched.

    Field-level checks live in the dataclass ``__post_init__`` methods; these
    are the execution-only constraints (chunking and multigrid strides) that
    would otherwise silently drop steps or mis-shape the hierarchy.
    """
    from src.solvers.linear import get_multigrid_levels

    get_multigrid_levels(grid_cfg)  # validates the restriction stride

    if sim_cfg.chunk_size > sim_cfg.NT_total:
        raise ValueError(
            f"chunk_size ({sim_cfg.chunk_size}) exceeds NT_total "
            f"({sim_cfg.NT_total}); the run would execute zero chunks."
        )
    if sim_cfg.NT_total % sim_cfg.chunk_size:
        raise ValueError(
            f"NT_total ({sim_cfg.NT_total}) must be divisible by chunk_size "
            f"({sim_cfg.chunk_size}); otherwise steps would be silently dropped."
        )


def validate_optimizer_settings(
    num_steps: int, lr: float, warmup_chunks: int | None = None
) -> None:
    """Validates resolved inverse-design optimizer settings."""
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    if lr <= 0:
        raise ValueError(f"lr must be positive, got {lr}")
    if warmup_chunks is not None and warmup_chunks < 0:
        raise ValueError(f"warmup_chunks must be non-negative, got {warmup_chunks}")


def config_from_attrs(attrs, config_class, prefix: str):
    """Reconstructs a config dataclass from flat HDF5 attributes.

    Counterpart of ``StateRecorder``'s generic ``asdict`` write loop, so the
    read path cannot drift from the dataclass definition. Missing keys fall
    back to dataclass defaults (legacy files, newly added fields); unknown
    keys are ignored (removed config fields).
    """
    kwargs = {}
    for f in fields(config_class):
        key = f"{prefix}_{f.name}"
        if key not in attrs:
            kwargs[f.name] = f.default
            continue

        value = attrs[key]
        if isinstance(f.type, type) and issubclass(f.type, Enum):
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            kwargs[f.name] = f.type(str(value))
        elif f.type is bool:
            kwargs[f.name] = str(value).lower() in ["true", "1", "y", "yes"]
        elif typing.get_origin(f.type) is tuple or f.type is tuple:
            kwargs[f.name] = tuple(float(v) for v in value)
        elif type(None) in typing.get_args(f.type):
            value_type = next(a for a in typing.get_args(f.type) if a is not type(None))
            kwargs[f.name] = None if value is None else value_type(value)
        else:
            kwargs[f.name] = typing.cast(typing.Callable, f.type)(value)
    return config_class(**kwargs)


def setup_run_env(args, *, require_fresh: bool = False) -> str:
    """Builds a unique hierarchical output directory using a config hash.

    ``require_fresh`` is used by simulation entry points: an existing run is
    never truncated silently. Readers (visualization/analysis) keep the
    default and simply resolve the existing directory.
    """

    # Short content-addressed identifier for the run directory
    short_hash = generate_context_aware_hash(args)[:6]

    # Construct a safe, bounded path
    folder_name = f"run_{short_hash}"
    run_dir = os.path.join(args.base_dir, args.scenario, folder_name)

    os.makedirs(run_dir, exist_ok=True)

    if require_fresh and not getattr(args, "overwrite", False):
        existing = [
            name
            for name in ("data.h5", "config.txt")
            if os.path.exists(os.path.join(run_dir, name))
        ]
        if existing:
            raise SystemExit(
                f"Refusing to overwrite existing run directory {run_dir} "
                f"({', '.join(existing)} present). Pass --overwrite to replace it."
            )

    return run_dir


def save_run_config(run_dir: str, args) -> str:
    """Writes every effective CLI/config value for this run to config.txt."""
    path = os.path.join(run_dir, "config.txt")
    with open(path, "w") as fh:
        for key in sorted(vars(args)):
            fh.write(f"{key} = {getattr(args, key)}\n")
    return path
