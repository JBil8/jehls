from dataclasses import asdict
from enum import Enum

import h5py
import numpy as np


class StateRecorder:
    def __init__(self, record_interval, grid):
        self.record_interval = record_interval
        self.history_p = []
        self.history_h = []
        self.history_t = []
        self.history_D = []
        self.history_V = []
        self.history_Force = []
        self.history_Fx = []
        self.history_Fy = []
        self.history_hc = []
        self.history_hmin = []
        self.history_residual = []
        self.grid = grid

    def record_scalars(
        self,
        t_chunk,
        D_chunk,
        V_chunk,
        Force_chunk,
        Fx_chunk,
        Fy_chunk,
        hc_chunk,
        hmin_chunk,
        res_chunk,
    ):
        # convert to numpy arrays for easier concatenation
        t_chunk = np.asarray(t_chunk)
        D_chunk = np.asarray(D_chunk)
        V_chunk = np.asarray(V_chunk)
        Force_chunk = np.asarray(Force_chunk)
        Fx_chunk = np.asarray(Fx_chunk)
        Fy_chunk = np.asarray(Fy_chunk)
        hc_chunk = np.asarray(hc_chunk)
        hmin_chunk = np.asarray(hmin_chunk)
        res_chunk = np.asarray(res_chunk)

        self.history_t.extend(t_chunk)
        self.history_D.extend(D_chunk)
        self.history_V.extend(V_chunk)
        self.history_Force.extend(Force_chunk)
        self.history_Fx.extend(Fx_chunk)
        self.history_Fy.extend(Fy_chunk)
        self.history_hc.extend(hc_chunk)
        self.history_hmin.extend(hmin_chunk)
        self.history_residual.extend(res_chunk)

    def record_grids(self, p_snap, h_snap):

        # convert to numpy arrays for easier concatenation
        p_snap = np.asarray(p_snap)
        h_snap = np.asarray(h_snap)

        self.history_p.append(p_snap)
        self.history_h.append(h_snap)

    def export_hdf5(
        self,
        filename: str,
        grid_cfg,
        phys_cfg,
        shape_cfg=None,
        pattern_cfg=None,
        sim_cfg=None,
    ):
        print(f"Exporting data to {filename}...")

        with h5py.File(filename, "w") as f:
            # Automatically serialize all dataclass attributes
            configs = {
                "grid": grid_cfg,
                "phys": phys_cfg,
                "shape": shape_cfg,
                "pattern": pattern_cfg,
                "sim": sim_cfg,
            }

            for prefix, cfg in configs.items():
                if cfg is None:
                    continue
                for k, v in asdict(cfg).items():
                    # HDF5 does not accept Enum objects directly, so extract the value
                    val = v.value if isinstance(v, Enum) else v
                    f.attrs[f"{prefix}_{k}"] = val

            # Alias for your visualization script
            f.attrs["mode"] = phys_cfg.scheme.value

            x = (
                np.linspace(-grid_cfg.L / 2, grid_cfg.L / 2, grid_cfg.N, endpoint=False)
                + grid_cfg.dx / 2
            )
            f.create_dataset("x_grid", data=x)
            f.create_dataset("time", data=np.array(self.history_t))
            f.create_dataset("D", data=np.array(self.history_D))
            f.create_dataset("V", data=np.array(self.history_V))
            f.create_dataset("Force", data=np.array(self.history_Force))
            f.create_dataset("Fx", data=np.array(self.history_Fx))
            f.create_dataset("Fy", data=np.array(self.history_Fy))
            f.create_dataset("h_central", data=np.array(self.history_hc))
            f.create_dataset("h_minimum", data=np.array(self.history_hmin))
            f.create_dataset("residual", data=np.array(self.history_residual))
            f.create_dataset("p_snapshots", data=np.stack(self.history_p, axis=0))
            f.create_dataset("h_snapshots", data=np.stack(self.history_h, axis=0))
