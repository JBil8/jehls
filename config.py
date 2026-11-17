from dataclasses import dataclass
from enum import Enum

from jax.tree_util import register_pytree_node_class


def pytree_config(static_fields: tuple[str, ...]):
    """Class decorator registering a frozen dataclass as a JAX pytree.

    Fields named in ``static_fields`` become aux_data (traced statically, e.g.
    array shapes); every other field becomes a child (traced dynamically).
    """

    def decorate(cls):
        static = tuple(f for f in cls.__dataclass_fields__ if f in static_fields)
        dynamic = tuple(f for f in cls.__dataclass_fields__ if f not in static_fields)

        def tree_flatten(self):
            children = tuple(getattr(self, f) for f in dynamic)
            aux_data = tuple(getattr(self, f) for f in static)
            return children, aux_data

        def tree_unflatten(aux_data, children):
            kwargs = dict(zip(static, aux_data, strict=True))
            kwargs.update(dict(zip(dynamic, children, strict=True)))
            return cls(**kwargs)

        cls.tree_flatten = tree_flatten
        cls.tree_unflatten = staticmethod(tree_unflatten)
        return register_pytree_node_class(cls)

    return decorate


class IntegrationScheme(Enum):
    INERTIAL = "inertial"
    LOAD_CONTROL = "load_control"
    PRESCRIBED_KINEMATICS = "prescribed"


class ShapeType(Enum):
    FLAT = "flat"
    AXISYMMETRIC = "axisymmetric"
    ELLIPSOID = "ellipsoid"
    LOBE = "lobe"


class PatternType(Enum):
    NONE = "none"
    GAUSSIAN_DEFECT = "gaussian_defect"
    WAVY_RIDGE = "wavy_ridge"
    CHEVRON = "chevron"
    RING_DEFECT = "ring_defect"
    SPIRAL = "spiral"
    ZERNIKE_SLIDER = "zernike_slider"


@pytree_config(static_fields=("N",))
@dataclass(frozen=True, eq=False)
class GridConfig:
    N: int = 128
    L: float = 3.0

    @property
    def dx(self) -> float:
        return self.L / self.N


@pytree_config(static_fields=("scheme",))
@dataclass(frozen=True, eq=False)
class PhysicsConfig:
    scheme: IntegrationScheme = IntegrationScheme.INERTIAL
    stokes: float = 100.0
    mass: float = 1.0  # for inertial scheme, need to adjust for others
    # target_load: 2 * pi / 3 for a Hertzian contact (load control and inertial schemes)
    target_load: float = 0.0
    beta_sliding: float = 0.0  # for tribology and steady sliding scenarios
    thermal_factor: float = 0.0  # for leidenfrost scenario
    prescribed_v: float = 0.0  # for prescribed kinematics scheme

    @property
    def lambda_lub(self) -> float:
        return 1.0 / self.stokes if self.stokes > 0 else 0.0


@pytree_config(static_fields=("shape_type", "n_lobs", "add_roughness"))
@dataclass(frozen=True, eq=False)
class ShapeConfig:
    n: float = 2.0
    shape_type: ShapeType = ShapeType.AXISYMMETRIC
    aspect_ratio: float = 1.0
    n_lobs: int = 3
    A_lobs: float = 0.1
    add_roughness: bool = False
    roughness_amp: float = 0.001


@pytree_config(static_fields=("pattern_enable", "pattern_type"))
@dataclass(frozen=True, eq=False)
class PatternConfig:
    pattern_enable: bool = False
    pattern_type: PatternType = PatternType.NONE
    pattern_amp: float = 0.05
    pattern_width: float = 0.1
    wavelength: float = 0.2
    start_x: float = 0.0
    phase_shift: float = 0.0
    angle: float = 0.0  # for chevron pattern
    n_spiral: int = 1  # for spiral pattern
    ring_radius: float = 1.0  # for ring defect pattern
    # Zernike slider topography (stationary/Eulerian: built from raw X, Y).
    # Modes are zero-mean, Y-symmetric Zernike polynomials of radial order <= 6;
    # zernike_coeffs must stay length-12 (the pytree treedef pins the length).
    zernike_radius: float = 1.25  # window radius; keep < L/2 so the disk fits
    zernike_max_amp: float = 0.10  # tanh envelope cap on the pointwise excursion
    zernike_coeffs: tuple = (0.0,) * 12


@pytree_config(
    static_fields=(
        "dt",
        "tolerance",
        "NT_ini",
        "NT_total",
        "chunk_size",
        "max_iter",
        "grid_save_interval",
        "scenario",
        "seed",
        "use_cavitation",
        "count_iterations",
        "batch_solves",
    )
)
@dataclass(frozen=True, eq=False)
class SimulationConfig:
    dt: float = 1e-2
    NT_ini: int = 100
    NT_total: int = 1000
    chunk_size: int = 50
    max_iter: int = 50
    tolerance: float = 1e-6
    grid_save_interval: int = 5
    initial_gap: float = 1.0
    scenario: str = "impact"
    seed: int = 42
    use_cavitation: bool = False  # cavitation flag
    count_iterations: bool = False  # per-solve CG diagnostics (unhashed, fwd-only)
    batch_solves: bool = False  # vmap the two CG solves (performance-only, unhashed)
    haar_margin: float = 2.0  # production per-level preconditioner dispatch:
    # level l runs the Haar detail-split smoother when the elasticity-dominated
    # mask area sum(h_l < haar_margin * h*_l) * dx_l^2 exceeds pi * r_contact^2
    # (unhashed, traced -> no recompile)
