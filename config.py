"""Frozen dataclass configuration and the enums that select behaviour.

Every config class is registered as a JAX pytree: fields listed as static
become ``aux_data`` (array shapes, enum choices) while the rest are dynamic
children, so a traced config can flow through jitted code. The CLI is
generated from these dataclass fields (see :mod:`src.utils.cli`), and
``__post_init__`` validates field-level invariants unless the value is a
tracer.
"""

from dataclasses import dataclass
from enum import Enum

from jax.core import Tracer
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
    """Time-integration scheme for the rigid-body degree of freedom.

    Attributes:
        INERTIAL: Second-order rigid-body dynamics with an implicit velocity
            update (two pressure lanes, superposed).
        LOAD_CONTROL: Quasi-static velocity chosen to match ``target_load``.
        PRESCRIBED_KINEMATICS: Velocity prescribed by ``prescribed_v``.
    """

    INERTIAL = "inertial"
    LOAD_CONTROL = "load_control"
    PRESCRIBED_KINEMATICS = "prescribed"


class ShapeType(Enum):
    """Rigid base-shape family.

    Attributes:
        FLAT: Plane.
        AXISYMMETRIC: Paraboloid-like axisymmetric indenter.
        ELLIPSOID: Ellipsoidal indenter with ``aspect_ratio``.
        LOBE: Lobed indenter with ``n_lobs`` and ``A_lobs``.
    """

    FLAT = "flat"
    AXISYMMETRIC = "axisymmetric"
    ELLIPSOID = "ellipsoid"
    LOBE = "lobe"


class PatternType(Enum):
    """Surface-topography pattern family.

    Sliding patterns are evaluated in the slider frame; ``GAUSSIAN_DEFECT``
    and ``ZERNIKE_SLIDER`` are Eulerian and do not move with ``x_shift``.

    Attributes:
        NONE: No pattern.
        GAUSSIAN_DEFECT: Stationary Gaussian bump.
        WAVY_RIDGE: Sinusoidal ridges that slide with the surface.
        CHEVRON: Angled chevron ridges.
        RING_DEFECT: Circular ridge.
        SPIRAL: Spiral ridges.
        ZERNIKE_SLIDER: Twelve-mode Zernike slider topography.
    """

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
    """Spatial discretisation.

    Attributes:
        N: Cells per side; must be a positive even integer. Static (aux_data),
            so changing it recompiles the solver.
        L: Physical domain side length.
    """

    N: int = 128
    L: float = 3.0

    def __post_init__(self) -> None:
        # tree_unflatten reconstructs configs with traced dynamic fields.
        if isinstance(self.N, Tracer) or isinstance(self.L, Tracer):
            return
        if self.N <= 0 or self.N % 2:
            raise ValueError(f"N must be a positive even integer, got {self.N}")
        if self.L <= 0:
            raise ValueError(f"L must be positive, got {self.L}")

    @property
    def dx(self) -> float:
        return self.L / self.N


@pytree_config(static_fields=("scheme",))
@dataclass(frozen=True, eq=False)
class PhysicsConfig:
    """Dimensionless physical parameters and the integration scheme.

    Attributes:
        scheme: Integration scheme (static, so it recompiles when changed).
        stokes: Stokes number.
        mass: Dimensionless rigid-body mass (inertial scheme).
        target_load: Target normal load. ``2*pi/3`` is the Hertzian value.
        beta_sliding: Sliding speed (tribology, steady sliding and impact).
        thermal_factor: Thermal source strength (leidenfrost).
        prescribed_v: Prescribed velocity (prescribed scheme).
    """

    scheme: IntegrationScheme = IntegrationScheme.INERTIAL
    stokes: float = 100.0
    mass: float = 1.0  # for inertial scheme, need to adjust for others
    # target_load: 2 * pi / 3 for a Hertzian contact (load control and inertial schemes)
    target_load: float = 0.0
    beta_sliding: float = 0.0  # for tribology and steady sliding scenarios
    thermal_factor: float = 0.0  # for leidenfrost scenario
    prescribed_v: float = 0.0  # for prescribed kinematics scheme

    def __post_init__(self) -> None:
        if isinstance(self.stokes, Tracer) or isinstance(self.mass, Tracer):
            return
        if self.stokes <= 0:
            raise ValueError(f"stokes must be positive, got {self.stokes}")
        if self.mass <= 0:
            raise ValueError(f"mass must be positive, got {self.mass}")

    @property
    def lambda_lub(self) -> float:
        return 1.0 / self.stokes if self.stokes > 0 else 0.0


@pytree_config(static_fields=("shape_type", "n_lobs", "add_roughness"))
@dataclass(frozen=True, eq=False)
class ShapeConfig:
    """Rigid base-shape and roughness parameters.

    Attributes:
        n: Indenter exponent (axisymmetric family).
        shape_type: Base-shape family (static).
        aspect_ratio: Ellipsoid aspect ratio.
        n_lobs: Number of lobes (static).
        A_lobs: Lobe amplitude.
        add_roughness: Enable fractal roughness (static).
        roughness_amp: Roughness amplitude (RMS scale).
    """

    n: float = 2.0
    shape_type: ShapeType = ShapeType.AXISYMMETRIC
    aspect_ratio: float = 1.0
    n_lobs: int = 3
    A_lobs: float = 0.1
    add_roughness: bool = False
    roughness_amp: float = 0.001

    def __post_init__(self) -> None:
        if isinstance(self.n, Tracer) or isinstance(self.roughness_amp, Tracer):
            return
        if self.n <= 0:
            raise ValueError(f"shape exponent n must be positive, got {self.n}")
        if self.aspect_ratio <= 0:
            raise ValueError(f"aspect_ratio must be positive, got {self.aspect_ratio}")
        if self.n_lobs < 1:
            raise ValueError(f"n_lobs must be at least 1, got {self.n_lobs}")
        if self.roughness_amp < 0:
            raise ValueError(
                f"roughness_amp must be non-negative, got {self.roughness_amp}"
            )


@pytree_config(static_fields=("pattern_enable", "pattern_type"))
@dataclass(frozen=True, eq=False)
class PatternConfig:
    """Surface-pattern (topography) parameters.

    Attributes:
        pattern_enable: Enable the pattern (static).
        pattern_type: Pattern family (static).
        pattern_amp: Pattern amplitude.
        pattern_width: Feature width scale.
        wavelength: Ridge wavelength.
        start_x: Pattern origin along X.
        phase_shift: Ridge phase offset.
        angle: Chevron angle.
        n_spiral: Number of spiral arms.
        ring_radius: Ring-defect radius.
        zernike_radius: Zernike window radius; keep below ``L/2``.
        zernike_max_amp: Pointwise cap of the Zernike excursion.
        zernike_coeffs: Twelve mode coefficients. The pytree treedef pins the
            length, so changing the mode count recompiles.
    """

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

    def __post_init__(self) -> None:
        if isinstance(self.pattern_amp, Tracer):
            return
        if len(self.zernike_coeffs) != 12:
            raise ValueError(
                "zernike_coeffs must have exactly 12 entries, got "
                f"{len(self.zernike_coeffs)}"
            )
        if not self.pattern_enable:
            return
        if self.pattern_width <= 0:
            raise ValueError(
                f"pattern_width must be positive, got {self.pattern_width}"
            )
        if self.wavelength <= 0:
            raise ValueError(f"wavelength must be positive, got {self.wavelength}")
        if self.n_spiral < 1:
            raise ValueError(f"n_spiral must be at least 1, got {self.n_spiral}")
        if self.zernike_radius <= 0:
            raise ValueError(
                f"zernike_radius must be positive, got {self.zernike_radius}"
            )
        if self.zernike_max_amp < 0:
            raise ValueError(
                f"zernike_max_amp must be non-negative, got {self.zernike_max_amp}"
            )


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
    """Time-stepping, solver and output controls.

    Attributes:
        dt: Time step (static).
        NT_ini: Number of startup ramp steps.
        NT_total: Total number of simulated steps; must be divisible by
            ``chunk_size``.
        chunk_size: Steps per compiled chunk (static).
        max_iter: Maximum CG iterations per solve (static).
        tolerance: Relative CG tolerance (static).
        grid_save_interval: Chunks between grid snapshots (static). Snapshots
            are written at chunk boundaries, so the step stride is
            ``grid_save_interval * chunk_size``.
        initial_gap: Starting separation before the startup ramp.
        scenario: Scenario name (static), selects the initialization ramp.
        seed: Random seed for fractal roughness (static).
        use_cavitation: Enable the half-Sommerfeld clamp (static). Not
            compatible with load-control or inertial schemes.
        count_iterations: Record CG iteration counters (static, forward-only).
        batch_solves: Vmap the two CG lanes (static, performance-only).
        haar_margin: Depth multiplier for the per-level Haar dispatch.
    """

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

    def __post_init__(self) -> None:
        if isinstance(self.dt, Tracer) or isinstance(self.NT_total, Tracer):
            return
        if self.dt <= 0:
            raise ValueError(f"dt must be positive, got {self.dt}")
        if self.NT_ini < 0:
            raise ValueError(f"NT_ini must be non-negative, got {self.NT_ini}")
        if self.NT_total <= 0:
            raise ValueError(f"NT_total must be positive, got {self.NT_total}")
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if self.max_iter <= 0:
            raise ValueError(f"max_iter must be positive, got {self.max_iter}")
        if self.tolerance <= 0:
            raise ValueError(f"tolerance must be positive, got {self.tolerance}")
        if self.grid_save_interval <= 0:
            raise ValueError(
                f"grid_save_interval must be positive, got {self.grid_save_interval}"
            )
        if self.seed < 0:
            raise ValueError(f"seed must be non-negative, got {self.seed}")
        if self.haar_margin <= 0:
            raise ValueError(f"haar_margin must be positive, got {self.haar_margin}")
