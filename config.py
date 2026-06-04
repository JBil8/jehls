from dataclasses import dataclass

@dataclass
class PhysicsConfig:
    dt: float
    stokes: float
    E_star: float = 1.0 

@dataclass
class ShapeConfig:
    c: float  
    n: float  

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
    max_iter: int = 500
    tolerance: float = 1e-6

# --- Define the global parameters here ---
grid_cfg = GridConfig(N=1024, L=3.0)
phys_cfg = PhysicsConfig(dt=1e-3, stokes=1000.0, E_star=1.0)
shape_cfg = ShapeConfig(c=0.5, n=3.0)
sim_cfg = SimulationConfig(dt=1e-3, NT_ini=100, NT_total=5000,
                           chunk_size=50, max_iter=50, tolerance=1e-5)