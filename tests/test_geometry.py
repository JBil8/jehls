import hashlib

import jax.numpy as jnp
import pytest

from config import GridConfig, PatternConfig, PatternType, ShapeConfig, ShapeType
from src.geometry import (
    BASE_SHAPE_REGISTRY,
    PATTERN_REGISTRY,
    compute_dynamic_shape,
    generate_base_shape,
)
from src.utils.grid import grid_coords

_, X, Y = grid_coords(GridConfig(N=16, L=3.0))

# Checksums captured from the pre-refactor src/physics/shapes.py. The move to
# the registry must stay bit-identical: the run-dir hash does not change, so a
# numerical drift would silently overwrite existing results.
BASE_GOLDEN = {
    "axisymmetric": "65aa390fb98c20b59a47394eb6d7393bb319089a596b5bb5a2897de4359074c6",
    "ellipsoid": "e4000e8203da24f1e290bc22eb59d172bbf383568b4457e6b18a002b1f0c68d8",
    "lobe": "de40a9ff402bd9a26bfeaf652d20065a3bef33228613ff83c24261c5f0cfac2b",
    "flat": "e5a00aa9991ac8a5ee3109844d84a55583bd20572ad3ffcd42792f3c36b183ad",
}

BASE_CFGS = {
    "axisymmetric": ShapeConfig(shape_type=ShapeType.AXISYMMETRIC, n=2.5),
    "ellipsoid": ShapeConfig(shape_type=ShapeType.ELLIPSOID, n=2.0, aspect_ratio=1.5),
    "lobe": ShapeConfig(
        shape_type=ShapeType.LOBE, n=2.0, aspect_ratio=1.2, n_lobs=4, A_lobs=0.15
    ),
    "flat": ShapeConfig(shape_type=ShapeType.FLAT),
}

PATTERN_GOLDEN = {
    "gaussian_defect": (
        "24d137273e236a0238d8687e0b572977fbcb2c4c68a6f6165f62820bc6049a87"
    ),
    "wavy_ridge": "e865101039079f06d87d70e82155e668673991ae037a13348348747150d984ae",
    "chevron": "9f727f2e295546fafab881afb4514d46fa34cd2edd3b70e47c64ec56b4e3146e",
    "ring_defect": "cdb8667d9757419ead01896535a3dca225402fb6468fd68d0d8a634a92c3db9e",
    "spiral": "7d093562476c18f6658806040c252eb1b0e0182fb9b398aac05e1d115c07faa3",
    "zernike_slider": (
        "de5afe787ffb66ad90893e73e8bff8cb1b8a95d5d3146a48bb140471364a56cc"
    ),
    "none": "e5a00aa9991ac8a5ee3109844d84a55583bd20572ad3ffcd42792f3c36b183ad",
}

PATTERN_KWARGS = {
    "gaussian_defect": dict(pattern_amp=0.05, pattern_width=0.3, start_x=0.2),
    "wavy_ridge": dict(pattern_amp=0.1, wavelength=0.4, phase_shift=0.2, start_x=0.1),
    "chevron": dict(
        pattern_amp=0.1, wavelength=0.5, angle=0.4, phase_shift=0.1, start_x=-0.2
    ),
    "ring_defect": dict(
        pattern_amp=0.1, pattern_width=0.2, ring_radius=0.6, start_x=0.1
    ),
    "spiral": dict(
        pattern_amp=0.1, wavelength=0.4, n_spiral=2, phase_shift=0.2, start_x=0.0
    ),
    "zernike_slider": dict(
        zernike_radius=1.25,
        zernike_max_amp=0.1,
        zernike_coeffs=(
            0.08,
            -0.05,
            0.03,
            0.02,
            -0.04,
            0.01,
            0.03,
            -0.02,
            0.05,
            -0.01,
            0.02,
            0.04,
        ),
    ),
    "none": {},
}

PATTERN_CFGS = {
    name: PatternConfig(pattern_enable=True, pattern_type=PatternType(name), **kw)
    for name, kw in PATTERN_KWARGS.items()
}

NON_SLIDING = (PatternType.GAUSSIAN_DEFECT, PatternType.ZERNIKE_SLIDER)
SLIDING = (
    PatternType.WAVY_RIDGE,
    PatternType.CHEVRON,
    PatternType.RING_DEFECT,
    PatternType.SPIRAL,
)


def _sha(array) -> str:
    return hashlib.sha256(jnp.asarray(array).tobytes()).hexdigest()


@pytest.mark.parametrize("name", sorted(BASE_CFGS))
def test_base_shape_golden(name):
    shape = generate_base_shape(X, Y, BASE_CFGS[name])
    assert _sha(shape) == BASE_GOLDEN[name]


@pytest.mark.parametrize("name", sorted(PATTERN_CFGS))
def test_pattern_golden(name):
    base = jnp.zeros_like(X)
    shape = compute_dynamic_shape(X, Y, base, 0.3, PATTERN_CFGS[name])
    assert _sha(shape) == PATTERN_GOLDEN[name]


def test_registries_cover_all_enum_members():
    assert set(BASE_SHAPE_REGISTRY) == set(ShapeType)
    assert set(PATTERN_REGISTRY) == set(PatternType)


def test_pattern_disabled_returns_base_bitwise():
    base = generate_base_shape(X, Y, BASE_CFGS["axisymmetric"])
    cfg = PatternConfig(pattern_enable=False, pattern_type=PatternType.CHEVRON)
    assert jnp.array_equal(compute_dynamic_shape(X, Y, base, 0.4, cfg), base)


@pytest.mark.parametrize("pattern_type", NON_SLIDING)
def test_non_sliding_patterns_ignore_x_shift(pattern_type):
    base = jnp.zeros_like(X)
    cfg = PATTERN_CFGS[pattern_type.value]
    s0 = compute_dynamic_shape(X, Y, base, 0.0, cfg)
    s1 = compute_dynamic_shape(X, Y, base, 0.37, cfg)
    assert jnp.array_equal(s0, s1)


@pytest.mark.parametrize("pattern_type", SLIDING)
def test_sliding_patterns_respond_to_x_shift(pattern_type):
    base = jnp.zeros_like(X)
    cfg = PATTERN_CFGS[pattern_type.value]
    s0 = compute_dynamic_shape(X, Y, base, 0.0, cfg)
    s1 = compute_dynamic_shape(X, Y, base, 0.37, cfg)
    assert not jnp.array_equal(s0, s1)


@pytest.mark.parametrize("name", sorted(BASE_CFGS))
def test_base_shapes_finite(name):
    assert bool(jnp.all(jnp.isfinite(generate_base_shape(X, Y, BASE_CFGS[name]))))


@pytest.mark.parametrize("name", sorted(PATTERN_CFGS))
def test_patterns_finite(name):
    base = jnp.zeros_like(X)
    shape = compute_dynamic_shape(X, Y, base, 0.3, PATTERN_CFGS[name])
    assert bool(jnp.all(jnp.isfinite(shape)))
