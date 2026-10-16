import os
import sys

import h5py
import numpy as np
import pyvista as pv

# Allow running this file directly from any directory
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from src.utils.cli import get_parser, setup_run_env
from src.utils.viz import build_grid_scalar_indices

# Headless-safe: off-screen rendering only (PNG/movie output)
pv.OFF_SCREEN = True

RENDER_RES = 512
WINDOW_SIZE = (1600, 1000)


def load_run_data(h5_file: str) -> tuple[dict, dict]:
    """Loads grids, scalars and config attributes from a run's data.h5."""
    with h5py.File(h5_file, "r") as f:
        data = {
            "x": np.asarray(f["x_grid"][:]),
            "p_snapshots": np.asarray(f["p_snapshots"][:]),
            "h_snapshots": np.asarray(f["h_snapshots"][:]),
            "time": np.asarray(f["time"][:]),
            "D": np.asarray(f["D"][:]),
        }
        attrs = dict(f.attrs)
    return data, attrs


def select_frame(data: dict, grid_scalar_indices: list[int], frame: str) -> int:
    """Resolves --frame (int | 'minD' | 'last') to a grid snapshot index."""
    n_grids = data["h_snapshots"].shape[0]
    if frame == "minD":
        idx_scalar = int(np.nanargmin(data["D"]))
        return int(np.argmin(np.abs(np.asarray(grid_scalar_indices) - idx_scalar)))
    if frame == "last":
        return n_grids - 1
    return int(frame) % n_grids


def compute_flux(
    x: np.ndarray, p: np.ndarray, h: np.ndarray, stokes: float, beta_sliding: float
) -> tuple[np.ndarray, np.ndarray]:
    """In-plane flux q = -stokes * h^3 grad(p) + beta * h (x and y components)."""
    dx = x[1] - x[0]
    dp_dx, dp_dy = np.gradient(p, dx, dx)
    qx = -stokes * h**3 * dp_dx + beta_sliding * h
    qy = -stokes * h**3 * dp_dy
    return qx, qy


def make_streamlines(
    x: np.ndarray,
    p: np.ndarray,
    h: np.ndarray,
    stokes: float,
    beta_sliding: float,
    n_seeds: int,
    tube_radius: float,
):
    """Flux streamlines in the gap plane with tube radius scaled by |q|."""
    qx, qy = compute_flux(x, p, h, stokes, beta_sliding)

    flux_plane = pv.StructuredGrid(*np.meshgrid(x, x, indexing="ij"), np.zeros_like(h))
    flux_plane.point_data["q"] = np.column_stack(
        (qx.ravel(order="F"), qy.ravel(order="F"), np.zeros(qx.size))
    )

    s = np.linspace(x[0], x[-1], n_seeds)
    SX, SY = np.meshgrid(s, s, indexing="ij")
    seeds = np.column_stack((SX.ravel(), SY.ravel(), np.zeros(SX.size)))

    streams = flux_plane.streamlines_from_source(
        seeds,
        vectors="q",
        integration_direction="both",
        max_steps=2000,
        initial_step_length=x[1] - x[0],
        max_step_length=4.0 * (x[1] - x[0]),
    )

    q_mag = np.linalg.norm(streams["q"], axis=1)
    streams.point_data["q_mag"] = q_mag
    return streams.tube(radius=tube_radius, scalars="q_mag")


def make_flux_heatmap(
    x: np.ndarray,
    p: np.ndarray,
    h: np.ndarray,
    stokes: float,
    beta_sliding: float,
    z_offset: float,
):
    """Floating plane at z_offset showing the |q| flux intensity."""
    qx, qy = compute_flux(x, p, h, stokes, beta_sliding)
    q_mag = np.sqrt(qx**2 + qy**2)
    plane = pv.StructuredGrid(
        *np.meshgrid(x, x, indexing="ij"), np.full_like(h, z_offset)
    )
    plane.point_data["|q|"] = q_mag.ravel(order="F")
    return plane


def resolve_focus_z(focus_z: float, h_snap: np.ndarray) -> float:
    """Camera focus height; -1 resolves to the pocket center cell."""
    if focus_z >= 0:
        return focus_z
    return float(h_snap[h_snap.shape[0] // 2, h_snap.shape[1] // 2])


def build_scene(
    x: np.ndarray,
    p_snap: np.ndarray,
    h_snap: np.ndarray,
    t_val: float,
    d_val: float,
    stokes: float,
    beta_sliding: float,
    args,
) -> pv.Plotter:
    """Assembles the 3D scene: substrate, deformed body at z=h, flux visuals."""
    stride = max(1, int(np.ceil(x.size / RENDER_RES)))
    xd = x[::stride]
    hd = h_snap[::stride, ::stride]
    pd = p_snap[::stride, ::stride]

    # L = float(x[-1] - x[0]) + float(x[1] - x[0])

    pl = pv.Plotter(off_screen=True, window_size=list(WINDOW_SIZE))
    pl.set_background("white")

    # plane = pv.Plane(i_size=L, j_size=L, direction=(0, 0, 1))
    # pl.add_mesh(plane, color="lightgray", opacity=0.5)

    body = pv.StructuredGrid(*np.meshgrid(xd, xd, indexing="ij"), hd)
    if args.color_pressure:
        pl.add_mesh(
            body,
            scalars=pd.ravel(order="F"),
            cmap="viridis",
            smooth_shading=True,
            show_scalar_bar=True,
        )
    else:
        pl.add_mesh(body, color="steelblue", smooth_shading=True)

    # if args.flux_plane:
    #     z_off = (
    #         args.flux_offset if args.flux_offset >= 0 else float(np.nanmax(hd)) + 0.25
    #     )
    #     heatmap = make_flux_heatmap(xd, pd, hd, stokes, beta_sliding, z_off)
    #     pl.add_mesh(
    #         heatmap,
    #         scalars="|q|",
    #         cmap="inferno",
    #         opacity=args.flux_opacity,
    #         show_scalar_bar=True,
    #     )

    # if args.streamlines:
    #     streams = make_streamlines(
    #         xd, pd, hd, stokes, beta_sliding, args.n_seeds, args.tube_radius
    #     )
    #     pl.add_mesh(
    #         streams, cmap="inferno", smooth_shading=True, show_scalar_bar=False
    #     )

    # pl.add_text(f"t = {t_val:.3f}   D = {d_val:.3f}", font_size=12, color="black")
    return pl


def set_camera(
    pl: pv.Plotter,
    angle_deg: float,
    elevation_deg: float,
    L: float,
    dist_factor: float,
    focus_z: float,
):
    """Positions the camera to image the deformed surface."""
    a = np.radians(angle_deg)
    r = dist_factor * L
    center = (0.0, 0.0, focus_z)
    pos = (
        r * np.cos(a),
        r * np.sin(a),
        focus_z - r * np.sin(np.radians(elevation_deg)),
    )
    pl.camera_position = [pos, center, (0, 0, 1)]


def add_scene_args(parser):
    parser.add_argument(
        "--frame", type=str, default="minD", help="int | 'minD' | 'last'"
    )
    parser.add_argument(
        "--color_pressure",
        type=lambda x: str(x).lower() in ["true", "1", "y", "yes"],
        default=True,
        help="Color the body surface by the pressure field",
    )
    parser.add_argument(
        "--streamlines",
        type=lambda x: str(x).lower() in ["true", "1", "y", "yes"],
        default=True,
        help="Add flux streamlines with |q|-scaled tube radius",
    )
    parser.add_argument(
        "--n_seeds", type=int, default=10, help="Streamline seed grid per axis"
    )
    parser.add_argument(
        "--tube_radius", type=float, default=0.008, help="Streamline base tube radius"
    )
    parser.add_argument(
        "--flux_plane",
        type=lambda x: str(x).lower() in ["true", "1", "y", "yes"],
        default=True,
        help="Add a |q| heatmap plane floating above the body",
    )
    parser.add_argument(
        "--flux_offset",
        type=float,
        default=-1.0,
        help="Heatmap plane height; -1 = auto above the body",
    )
    parser.add_argument(
        "--flux_opacity", type=float, default=0.6, help="Heatmap plane opacity"
    )
    parser.add_argument(
        "--cam_angle", type=float, default=35.0, help="Camera azimuth (deg)"
    )
    parser.add_argument(
        "--cam_elevation", type=float, default=40.0, help="Camera elevation (deg)"
    )
    parser.add_argument(
        "--cam_dist", type=float, default=1.6, help="Camera distance in units of L"
    )
    parser.add_argument(
        "--focus_z", type=float, default=-1.0, help="Camera focus height; -1 = auto"
    )


def main():
    parser = get_parser()
    add_scene_args(parser)
    args = parser.parse_args()

    target_dir = setup_run_env(args)
    data_file = os.path.join(target_dir, "data.h5")
    if not os.path.exists(data_file):
        print(f"Error: No simulation data found at {data_file}")
        sys.exit(1)

    data, attrs = load_run_data(data_file)
    stokes = float(attrs["phys_stokes"])
    beta_sliding = float(attrs["phys_beta_sliding"])

    grid_scalar_indices = build_grid_scalar_indices(
        args, len(data["time"]), data["h_snapshots"].shape[0]
    )

    idx = select_frame(data, grid_scalar_indices, args.frame)
    idx_scalar = grid_scalar_indices[idx]
    d_val = float(data["D"][idx_scalar])
    t_val = float(data["time"][idx_scalar])
    h_snap = data["h_snapshots"][idx]

    pl = build_scene(
        data["x"],
        data["p_snapshots"][idx],
        h_snap,
        t_val,
        d_val,
        stokes,
        beta_sliding,
        args,
    )
    L = float(data["x"][-1] - data["x"][0]) + float(data["x"][1] - data["x"][0])
    set_camera(
        pl,
        args.cam_angle,
        args.cam_elevation,
        L,
        args.cam_dist,
        resolve_focus_z(args.focus_z, h_snap),
    )

    out_path = os.path.join(target_dir, f"render_{args.frame}.png")
    pl.screenshot(out_path)
    print(f"Rendered {out_path}")


if __name__ == "__main__":
    main()
