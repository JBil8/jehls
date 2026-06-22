from dataclasses import dataclass
from enum import Enum


class IntegrationScheme(Enum):
    INERTIAL = "inertial"  # V updates via F = ma
    LOAD_CONTROL = "load_control"  # V updates implicitly to match target_load
    PRESCRIBED_KINEMATICS = (
        "prescribed"  # V is held constant (e.g., constant pull for adhesion)
    )


class ShapeType(Enum):
    FLAT = "flat"
    AXISYMMETRIC = "axisymmetric"
    ELLIPSOID = "ellipsoid"
    LOBE = "lobe"


class PatternType(Enum):
    NONE = "none"
    GAUSSIAN_DEFECT = "gaussian_defect"
    WAVY_RIDGE = "wavy_ridge"


@dataclass(frozen=True)
class GridConfig:
    N: int = 128
    L: float = 3.0

    @property
    def dx(self) -> float:
        return self.L / self.N


@dataclass(frozen=True)
class PhysicsConfig:
    scheme: IntegrationScheme = IntegrationScheme.INERTIAL

    dt: float = 1e-3
    stokes: float = 1000.0
    E_star: float = 1.0
    mass: float = 1.0
    target_load: float = 1.0

    # Active Physics Sources (0.0 = disabled)
    beta_sliding: float = 0.0  # sliding velocity
    thermal_factor: float = 0.0  # 12 * eta * kappa * delta_T / (L_latent * rho)

    # Legacy alias support if needed for tribology
    @property
    def lambda_lub(self) -> float:
        return 1.0 / self.stokes if self.stokes > 0 else 0.0


@dataclass(frozen=True)
class ShapeConfig:
    c: float = 0.5
    n: float = 2.0
    type: ShapeType = ShapeType.AXISYMMETRIC
    add_roughness: bool = False
    roughness_amp: float = 0.0


@dataclass(frozen=True)
class PatternConfig:
    enable: bool = False
    type: PatternType = PatternType.NONE
    amplitude: float = 0.05
    width: float = 0.1
    wavelength: float = 0.2
    start_x: float = -1.5


@dataclass(frozen=True)
class SimulationConfig:
    dt: float = 1e-3
    NT_ini: int = 100
    NT_total: int = 1000
    chunk_size: int = 10
    max_iter: int = 500
    tolerance: float = 1e-6
