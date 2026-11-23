from dataclasses import fields
from enum import Enum
from pathlib import Path

import numpy as np
import pytest

from config import (
    GridConfig,
    IntegrationScheme,
    PatternConfig,
    PatternType,
    PhysicsConfig,
    ShapeConfig,
    ShapeType,
    SimulationConfig,
)
from src.utils.cli import (
    PATTERN_HASH_DEPS,
    SHAPE_HASH_DEPS,
    config_from_attrs,
    generate_context_aware_hash,
    get_parser,
    save_run_config,
    setup_run_env,
)

# Hashes captured from the pre-refactor tree: moving the geometry module into a
# registry must not change the run-directory hash for existing configs.
HASH_GOLDEN = {
    "impact_axisym": "ddcfe48b",
    "tribology_chevron": "98bc2037",
    "tribology_ring": "6ee1eb48",
    "adhesion_flat_rough": "99f81300",
    "steady_spiral": "4d9f564d",
    "zernike": "80f7b94e",
    "impact_lobe": "4578e034",
    "inertial_mass": "45151551",
}

HASH_ARGVS = {
    "impact_axisym": [
        "--scenario",
        "impact",
        "--shape_type",
        "axisymmetric",
        "--n",
        "2.0",
    ],
    "tribology_chevron": [
        "--scenario",
        "tribology",
        "--scheme",
        "load_control",
        "--beta_sliding",
        "1.0",
        "--pattern_enable",
        "True",
        "--pattern_type",
        "chevron",
    ],
    "tribology_ring": [
        "--scenario",
        "tribology",
        "--pattern_enable",
        "True",
        "--pattern_type",
        "ring_defect",
        "--ring_radius",
        "0.7",
    ],
    "adhesion_flat_rough": [
        "--scenario",
        "adhesion",
        "--shape_type",
        "flat",
        "--initial_gap",
        "0.5",
        "--add_roughness",
        "True",
        "--roughness_amp",
        "0.003",
    ],
    "steady_spiral": [
        "--scenario",
        "steady_sliding",
        "--pattern_enable",
        "True",
        "--pattern_type",
        "spiral",
        "--n_spiral",
        "2",
    ],
    "zernike": [
        "--scenario",
        "tribology",
        "--pattern_enable",
        "True",
        "--pattern_type",
        "zernike_slider",
        "--zernike_coeffs",
        "0.1,0,0,0,0,0,0,0,0,0,0,0",
    ],
    "impact_lobe": [
        "--scenario",
        "impact",
        "--shape_type",
        "lobe",
        "--n_lobs",
        "5",
        "--A_lobs",
        "0.2",
    ],
    "inertial_mass": [
        "--scenario",
        "impact",
        "--scheme",
        "inertial",
        "--mass",
        "2.5",
        "--target_load",
        "1.0",
    ],
}


def test_save_run_config_writes_all_args(tmp_path):
    """config.txt round-trips every effective CLI value for the run."""
    args = get_parser().parse_args(["--scenario", "impact", "--N", "64", "--L", "2.0"])

    path = save_run_config(str(tmp_path), args)

    assert path == str(tmp_path / "config.txt")
    lines = (tmp_path / "config.txt").read_text().splitlines()
    written = dict(line.split(" = ", 1) for line in lines)
    assert written["scenario"] == "impact"
    assert written["N"] == "64"
    assert written["L"] == "2.0"
    assert set(written) == set(vars(args))


@pytest.mark.parametrize("case", sorted(HASH_ARGVS))
def test_generate_context_aware_hash_stable(case):
    args = get_parser().parse_args(HASH_ARGVS[case])
    assert generate_context_aware_hash(args) == HASH_GOLDEN[case]


def test_hash_includes_non_default_roughness_seed():
    base = ["--scenario", "impact", "--add_roughness", "True"]
    a = get_parser().parse_args(base)
    b = get_parser().parse_args([*base, "--seed", "7"])
    assert generate_context_aware_hash(a) != generate_context_aware_hash(b)


def test_hash_includes_non_default_initial_gap_for_impact():
    base = ["--scenario", "impact"]
    a = get_parser().parse_args(base)
    b = get_parser().parse_args([*base, "--initial_gap", "0.5"])
    assert generate_context_aware_hash(a) != generate_context_aware_hash(b)


def test_setup_run_env_refuses_existing_run(tmp_path):
    args = get_parser().parse_args(
        ["--scenario", "impact", "--N", "64", "--base_dir", str(tmp_path)]
    )
    run_dir = setup_run_env(args, require_fresh=True)
    Path(run_dir, "data.h5").write_bytes(b"existing")

    with pytest.raises(SystemExit, match="Refusing to overwrite"):
        setup_run_env(args, require_fresh=True)

    args.overwrite = True
    assert setup_run_env(args, require_fresh=True) == run_dir


def test_hash_deps_cover_all_enum_members():
    assert set(SHAPE_HASH_DEPS) == {shape.value for shape in ShapeType}
    assert set(PATTERN_HASH_DEPS) == {pattern.value for pattern in PatternType}


def _as_h5_attrs(cfg, prefix):
    """Mimics StateRecorder's asdict loop plus h5py's scalar/array coercion."""
    attrs = {}
    for f in fields(cfg):
        value = getattr(cfg, f.name)
        if isinstance(value, Enum):
            value = value.value
        if isinstance(value, bool):
            value = np.bool_(value)
        elif isinstance(value, int):
            value = np.int64(value)
        elif isinstance(value, float):
            value = np.float64(value)
        elif isinstance(value, tuple):
            value = np.asarray(value, dtype=float)
        attrs[f"{prefix}_{f.name}"] = value
    return attrs


CONFIG_CASES = [
    ("grid", GridConfig(N=64, L=4.0)),
    (
        "phys",
        PhysicsConfig(
            scheme=IntegrationScheme.INERTIAL,
            stokes=50.0,
            mass=2.0,
            target_load=1.5,
            beta_sliding=0.3,
        ),
    ),
    (
        "shape",
        ShapeConfig(
            shape_type=ShapeType.LOBE,
            n=2.5,
            aspect_ratio=1.2,
            n_lobs=5,
            A_lobs=0.2,
            add_roughness=True,
            roughness_amp=0.003,
        ),
    ),
    (
        "pattern",
        PatternConfig(
            pattern_enable=True,
            pattern_type=PatternType.ZERNIKE_SLIDER,
            pattern_amp=0.07,
            wavelength=0.3,
            angle=0.4,
            n_spiral=2,
            ring_radius=0.8,
            zernike_radius=1.1,
            zernike_max_amp=0.08,
            zernike_coeffs=tuple(float(i) / 100.0 for i in range(12)),
        ),
    ),
    (
        "sim",
        SimulationConfig(
            dt=2e-3,
            NT_total=123,
            scenario="tribology",
            seed=7,
            use_cavitation=True,
        ),
    ),
]


@pytest.mark.parametrize("prefix,cfg", CONFIG_CASES)
def test_config_from_attrs_roundtrip(prefix, cfg):
    attrs = _as_h5_attrs(cfg, prefix)
    restored = config_from_attrs(attrs, type(cfg), prefix)
    for f in fields(cfg):
        assert getattr(restored, f.name) == getattr(cfg, f.name)


def test_config_from_attrs_falls_back_to_defaults():
    attrs = {"shape_shape_type": "lobe"}
    restored = config_from_attrs(attrs, ShapeConfig, "shape")
    assert restored.shape_type is ShapeType.LOBE
    assert restored.n == ShapeConfig().n
    assert restored.add_roughness is False


def test_config_from_attrs_ignores_unknown_keys():
    attrs = {"shape_shape_type": "flat", "shape_obsolete_param": 3.0}
    restored = config_from_attrs(attrs, ShapeConfig, "shape")
    assert restored.shape_type is ShapeType.FLAT
    assert not hasattr(restored, "obsolete_param")
