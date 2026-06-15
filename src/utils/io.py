import h5py
import jax
import numpy as np
from typing import List
from src.state import SimulationState
from config import GridConfig

class StateRecorder:
    def __init__(self, record_interval: int, grid: GridConfig):
        self.record_interval = record_interval
        self.dx = grid.dx
        self.N = grid.N
        
        # Local metrics
        self.history_p: List[np.ndarray] = []
        self.history_h: List[np.ndarray] = []
        self.history_D: List[float] = []
        self.history_V: List[float] = []
        self.history_t: List[float] = []
        
        # Global metrics
        self.history_F: List[float] = []
        self.history_hc: List[float] = []
        self.minimum_h: List[float] = []

        # Tribology mode metrics
        self.history_Fx: List[float] = []
        self.history_Fy: List[float] = []

        # Residual tracking for convergence monitoring
        self.history_residual: List[float] = []

    def record(self, state: SimulationState):
        """
        Pulls data from the GPU asynchronously and computes macroscopic scalars on the host.
        """
        if state.step % self.record_interval == 0:
            p_host = jax.device_get(state.p)
            h_host = jax.device_get(state.h)
            
            self.history_p.append(p_host)
            self.history_h.append(h_host)
            self.history_D.append(float(state.D))
            self.history_V.append(float(state.V))
            self.history_t.append(float(state.t))
            
            # Record tangential force components directly from state scalars
            self.history_Fx.append(float(state.Fx))
            self.history_Fy.append(float(state.Fy))

            # 2D Integral for total force
            force = float(np.sum(p_host) * self.dx**2)
            self.history_F.append(force)
            
            # Minimum film thickness
            min_h = float(np.min(h_host))
            self.minimum_h.append(min_h)
            
            # Central thickness: average of the 4 innermost cells for an even grid
            mid = self.N // 2
            hc = float(np.mean(h_host[mid-1:mid+1, mid-1:mid+1]))
            self.history_hc.append(hc)

            # Residual
            self.history_residual.append(float(state.residual))

    def export_hdf5(self, filename: str, grid: GridConfig):
        """
        Writes the buffered contiguous data to disk sequentially.
        """
        print(f"Exporting data to {filename}...")
        
        P_arr = np.stack(self.history_p, axis=0)
        H_arr = np.stack(self.history_h, axis=0)
        
        x = np.linspace(-grid.L/2, grid.L/2, grid.N, endpoint=False) + grid.dx/2
        
        with h5py.File(filename, "w") as f:
            # Grid
            f.create_dataset("x_grid", data=x)
            
            # 1D Time Series
            f.create_dataset("time", data=np.array(self.history_t))
            f.create_dataset("D", data=np.array(self.history_D))
            f.create_dataset("V", data=np.array(self.history_V))
            f.create_dataset("Force", data=np.array(self.history_F))
            f.create_dataset("h_central", data=np.array(self.history_hc))
            f.create_dataset("h_minimum", data=np.array(self.minimum_h))
            
            # --- Write Tangential Forces ---
            f.create_dataset("Fx", data=np.array(self.history_Fx))
            f.create_dataset("Fy", data=np.array(self.history_Fy))

            # --- Write Residuals ---
            f.create_dataset("residual", data=np.array(self.history_residual))

            # 3D Spatiotemporal Data (t, x, y)
            f.create_dataset("p_snapshots", data=P_arr, compression="gzip", compression_opts=4)
            f.create_dataset("h_snapshots", data=H_arr, compression="gzip", compression_opts=4)
            
        print("Export complete.")