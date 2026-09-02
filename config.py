from dataclasses import dataclass
from enum import Enum

import jax.numpy as jnp
from jax.tree_util import register_pytree_node_class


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


@register_pytree_node_class
@dataclass(frozen=True, eq=False)
class GridConfig:
    N: int = 128
    L: float = 3.0

    @property
    def dx(self) -> float:
        return self.L / self.N

    def tree_flatten(self):
        # Dynamic: physical dimensions
        children = (self.L,)
        # Static: grid resolution (dictates array shapes)
        aux_data = (self.N,)
        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        (N,) = aux_data
        (L,) = children
        return cls(N=N, L=L)


@register_pytree_node_class
@dataclass(frozen=True, eq=False)
class PhysicsConfig:
    scheme: IntegrationScheme = IntegrationScheme.INERTIAL
    stokes: float = 1000.0
    E_star: float = jnp.pi / 2
    mass: float = jnp.pi / 2
    target_load: float = 0.0  # for load control and inertial schemes (should be 2 * pi / 3 for a Hertzian contact)
    beta_sliding: float = 0.0  # for tribology and steady sliding scenarios
    thermal_factor: float = 0.0  # for leidenfrost scenario
    prescribed_v: float = 0.0  # for prescribed kinematics scheme

    @property
    def lambda_lub(self) -> float:
        return 1.0 / self.stokes if self.stokes > 0 else 0.0

    def tree_flatten(self):
        # Dynamic: physics parameters
        children = (
            self.stokes,
            self.E_star,
            self.mass,
            self.target_load,
            self.beta_sliding,
            self.thermal_factor,
            self.prescribed_v,
        )
        # Static: integration scheme
        aux_data = (self.scheme,)
        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        (scheme,) = aux_data
        (
            stokes,
            E_star,
            mass,
            target_load,
            beta_sliding,
            thermal_factor,
            prescribed_v,
        ) = children
        return cls(
            scheme=scheme,
            stokes=stokes,
            E_star=E_star,
            mass=mass,
            target_load=target_load,
            beta_sliding=beta_sliding,
            thermal_factor=thermal_factor,
            prescribed_v=prescribed_v,
        )


@register_pytree_node_class
@dataclass(frozen=True, eq=False)
class ShapeConfig:
    c: float = 0.5
    n: float = 2.0
    shape_type: ShapeType = ShapeType.AXISYMMETRIC
    aspect_ratio: float = 1.0
    n_lobs: int = 3
    A_lobs: float = 0.1
    add_roughness: bool = False
    roughness_amp: float = 0.001

    def tree_flatten(self):
        # Dynamic: geometric coefficients
        children = (self.c, self.n, self.aspect_ratio, self.A_lobs, self.roughness_amp)
        # Static: shape type, lobe count, boolean flags
        aux_data = (self.shape_type, self.n_lobs, self.add_roughness)
        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        shape_type, n_lobs, add_roughness = aux_data
        c, n, aspect_ratio, A_lobs, roughness_amp = children
        return cls(
            shape_type=shape_type,
            n_lobs=n_lobs,
            add_roughness=add_roughness,
            c=c,
            n=n,
            aspect_ratio=aspect_ratio,
            A_lobs=A_lobs,
            roughness_amp=roughness_amp,
        )


@register_pytree_node_class
@dataclass(frozen=True, eq=False)
class PatternConfig:
    enable: bool = False
    pattern_type: PatternType = PatternType.NONE
    amplitude: float = 0.05
    width: float = 0.1
    wavelength: float = 0.2
    start_x: float = -1.5
    phase_shift: float = 0.0
    angle: float = 0.0  # for chevron pattern

    def tree_flatten(self):
        # Dynamic: pattern dimensions
        children = (
            self.amplitude,
            self.width,
            self.wavelength,
            self.start_x,
            self.phase_shift,
            self.angle,
        )
        # Static: enable flag and pattern type
        aux_data = (self.enable, self.pattern_type)
        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        enable, pattern_type = aux_data
        amplitude, width, wavelength, start_x, phase_shift, angle = children
        return cls(
            enable=enable,
            pattern_type=pattern_type,
            amplitude=amplitude,
            width=width,
            wavelength=wavelength,
            start_x=start_x,
            phase_shift=phase_shift,
            angle=angle,
        )


@register_pytree_node_class
@dataclass(frozen=True, eq=False)
class SimulationConfig:
    dt: float = 1e-2
    NT_ini: int = 100
    NT_total: int = 1000
    chunk_size: int = 30
    max_iter: int = 50
    tolerance: float = 1e-6
    grid_save_interval: int = 5
    initial_gap: float = 1.0

    def tree_flatten(self):
        # Dynamic
        children = self.initial_gap

        # Static: Loop bounds, iteration counts, and integer flags
        aux_data = (
            self.dt,
            self.tolerance,
            self.NT_ini,
            self.NT_total,
            self.chunk_size,
            self.max_iter,
            self.grid_save_interval,
        )
        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        NT_ini, NT_total, chunk_size, max_iter, grid_save_interval, dt, tolerance = (
            aux_data
        )
        (initial_gap,) = children

        return cls(
            NT_ini=NT_ini,
            NT_total=NT_total,
            chunk_size=chunk_size,
            max_iter=max_iter,
            dt=dt,
            tolerance=tolerance,
            grid_save_interval=grid_save_interval,
            initial_gap=initial_gap,
        )
