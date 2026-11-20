"""Geometry and surface topography evaluation.

Public API:

- ``generate_base_shape`` — rigid base shape from ``ShapeConfig``
- ``apply_fractal_roughness`` — fractal roughness post-process
- ``compute_dynamic_shape`` — base + roughness + sliding/Eulerian pattern

Adding a shape or pattern (keep the run-dir hashes stable):

1. ``config.py``: add the enum member; add any new ``ShapeConfig`` /
   ``PatternConfig`` fields (with defaults). The CLI is generated from the
   dataclass fields automatically.
2. This package: add an evaluator and a registry entry in ``base_shapes.py``
   (signature ``(X, Y, cfg)``) or ``patterns.py`` (signature
   ``(X, Y, x_local, cfg)``; ignore ``x_local`` for non-sliding patterns).
3. ``src/utils/cli.py``: add the result-affecting fields to
   ``SHAPE_HASH_DEPS`` / ``PATTERN_HASH_DEPS`` so runs get distinct hashes.
4. ``tests/test_geometry.py``: registry completeness is automatic; add a
   value/symmetry test and, if the shape moves with ``x_shift``, update
   ``tests/test_sliding_identity.py``.
5. Optional: register an inverse-design entry in ``optimization/designs.py``.

``src/utils/viz.py`` reconstructs configs generically from HDF5 attrs, so new
fields need no viz plumbing as long as they have defaults.
"""

from src.geometry.base_shapes import BASE_SHAPE_REGISTRY, generate_base_shape
from src.geometry.patterns import PATTERN_REGISTRY, compute_dynamic_shape
from src.geometry.roughness import apply_fractal_roughness

__all__ = [
    "BASE_SHAPE_REGISTRY",
    "PATTERN_REGISTRY",
    "apply_fractal_roughness",
    "compute_dynamic_shape",
    "generate_base_shape",
]
