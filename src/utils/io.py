from dataclasses import asdict
from enum import Enum

import h5py
import numpy as np


class StateRecorder:
    def __init__(
        self,
        filename: str,
        grid_cfg,
        phys_cfg,
        shape_cfg=None,
        pattern_cfg=None,
        sim_cfg=None,
    ):
        self.filename = filename
        self.grid = grid_cfg

        print(f"Initializing HDF5 stream at {self.filename}...")

        # Create the file and initialize all datasets with infinite maxshape
        with h5py.File(self.filename, "w") as f:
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
                    val = v.value if isinstance(v, Enum) else v
                    f.attrs[f"{prefix}_{k}"] = val

            f.attrs["mode"] = phys_cfg.scheme.value

            x = (
                np.linspace(-grid_cfg.L / 2, grid_cfg.L / 2, grid_cfg.N, endpoint=False)
                + grid_cfg.dx / 2
            )
            f.create_dataset("x_grid", data=x)

            # 1D Scalar Arrays
            scalar_keys = [
                "time",
                "D",
                "V",
                "Force",
                "Fx",
                "Fy",
                "h_central",
                "h_minimum",
                "residual",
                "x_shift",
            ]
            for key in scalar_keys:
                f.create_dataset(key, shape=(0,), maxshape=(None,), dtype=float)

            # 3D Grid Arrays (Time, X, Y)
            N = grid_cfg.N
            f.create_dataset(
                "p_snapshots",
                shape=(0, N, N),
                maxshape=(None, N, N),
                dtype=float,
                compression="gzip",
            )
            f.create_dataset(
                "h_snapshots",
                shape=(0, N, N),
                maxshape=(None, N, N),
                dtype=float,
                compression="gzip",
            )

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
        x_shift_chunk,
    ):
        data_map = {
            "time": np.asarray(t_chunk),
            "D": np.asarray(D_chunk),
            "V": np.asarray(V_chunk),
            "Force": np.asarray(Force_chunk),
            "Fx": np.asarray(Fx_chunk),
            "Fy": np.asarray(Fy_chunk),
            "h_central": np.asarray(hc_chunk),
            "h_minimum": np.asarray(hmin_chunk),
            "residual": np.asarray(res_chunk),
            "x_shift": np.asarray(x_shift_chunk),
        }

        chunk_len = len(data_map["time"])

        # Open in append mode, resize the datasets, and inject the new chunk
        with h5py.File(self.filename, "a") as f:
            for key, array in data_map.items():
                dset = f[key]
                current_len = dset.shape[0]
                dset.resize(current_len + chunk_len, axis=0)
                dset[current_len:] = array
            f.flush()

    def record_grids(self, p_snap, h_snap):
        p_snap = np.asarray(p_snap)
        h_snap = np.asarray(h_snap)

        with h5py.File(self.filename, "a") as f:
            for key, array in [("p_snapshots", p_snap), ("h_snapshots", h_snap)]:
                dset = f[key]
                current_len = dset.shape[0]
                dset.resize(current_len + 1, axis=0)
                # Expand dims to (1, N, N) for stacking on axis 0
                dset[current_len:] = array[np.newaxis, ...]
            f.flush()
