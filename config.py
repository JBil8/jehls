from dataclasses import dataclass
from enum import Enum

@dataclass
class PhysicsConfig:
    dt: float
    stokes: float
    E_star: float = 1.0 

class ShapeType(Enum):
    AXISYMMETRIC = "axisymmetric"
    ELLIPSOID = "ellipsoid"
    LOBE = "lobe"

@dataclass
class ShapeConfig:
    type: ShapeType
    c: float  
    n: float  
    aspect_ratio: float = 1.0
    n_lobs: int = 3
    A_lobs: float = 0.1

    # roughneees
    add_roughness: bool = False
    roughness_amp: float = 0.01
    rough_freq : float = 5.0

@dataclass
class GridConfig:
    N: int
    L: float
    @property
    def dx(self) -> float:
        return self.L / self.N

@dataclass
class SimulationConfig:
    dt: float
    NT_ini: int
    NT_total: int
    chunk_size: int
    max_iter: int = 50
    tolerance: float = 1e-6

# --- Define the global parameters here ---
grid_cfg = GridConfig(N=512, L=3.0)
phys_cfg = PhysicsConfig(dt=1e-3, stokes=1000.0, E_star=1.0)
# shape_cfg = ShapeConfig(c=0.5, n=2.0, type=ShapeType.ELLIPSOID, aspect_ratio=1.5)
# shape_cfg = ShapeConfig(c=0.5, n=2.0, type=ShapeType.LOBE, n_lobs=3, A_lobs=0.15)
shape_cfg = ShapeConfig(c=0.5, n=2.0, type=ShapeType.AXISYMMETRIC, add_roughness=True, roughness_amp=0.02, rough_freq=5.0)
sim_cfg = SimulationConfig(dt=5e-4, NT_ini=200, NT_total=10000,
                           chunk_size=100, max_iter=1000, tolerance=1e-6)