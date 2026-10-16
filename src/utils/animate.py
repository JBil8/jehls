import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

# Allow running this file directly from any directory
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from src.utils.cli import get_parser, setup_run_env
from src.utils.render import (
    add_scene_args,
    build_scene,
    load_run_data,
    resolve_focus_z,
    set_camera,
)
from src.utils.viz import build_grid_scalar_indices


def render_animation(data, attrs, args, frames_dir: Path) -> int:
    """Renders one PNG frame per saved snapshot with an orbiting camera."""
    stokes = float(attrs["phys_stokes"])
    beta_sliding = float(attrs["phys_beta_sliding"])
    x = data["x"]
    L = float(x[-1] - x[0]) + float(x[1] - x[0])

    grid_scalar_indices = build_grid_scalar_indices(
        args, len(data["time"]), data["h_snapshots"].shape[0]
    )

    n_grids = data["h_snapshots"].shape[0]
    angles = np.linspace(0.0, 360.0, n_grids, endpoint=False)

    n_frames = 0
    for i in range(n_grids):
        idx_scalar = grid_scalar_indices[i]
        d_val = float(data["D"][idx_scalar])
        t_val = float(data["time"][idx_scalar])
        h_snap = data["h_snapshots"][i]
        if not np.isfinite(h_snap).all():
            print(f"Skipping frame {i}: non-finite field")
            continue

        pl = build_scene(
            x, data["p_snapshots"][i], h_snap, t_val, d_val, stokes, beta_sliding, args
        )
        set_camera(
            pl,
            float(angles[i]),
            args.cam_elevation,
            L,
            args.cam_dist,
            resolve_focus_z(args.focus_z, h_snap),
        )
        pl.screenshot(str(frames_dir / f"frame_{i:04d}.png"))
        pl.close()
        n_frames += 1
    return n_frames


def encode_mp4(frames_dir: Path, out_path: Path, fps: int) -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found; install it or keep the PNG frames")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(frames_dir / "frame_%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_path),
        ],
        check=True,
        capture_output=True,
    )


def main():
    parser = get_parser()
    add_scene_args(parser)
    parser.add_argument("--fps", type=int, default=5, help="Movie frame rate")
    parser.add_argument(
        "--keep_frames",
        type=lambda x: str(x).lower() in ["true", "1", "y", "yes"],
        default=False,
        help="Keep the intermediate PNG frames",
    )
    args = parser.parse_args()

    target_dir = setup_run_env(args)
    data_file = os.path.join(target_dir, "data.h5")
    if not os.path.exists(data_file):
        print(f"Error: No simulation data found at {data_file}")
        sys.exit(1)

    data, attrs = load_run_data(data_file)

    frames_dir = Path(target_dir) / "frames"
    frames_dir.mkdir(exist_ok=True)

    n_frames = render_animation(data, attrs, args, frames_dir)
    if n_frames == 0:
        print("No renderable frames found")
        sys.exit(1)

    out_path = Path(target_dir) / "animation.mp4"
    encode_mp4(frames_dir, out_path, args.fps)
    print(f"Encoded {out_path} ({n_frames} frames at {args.fps} fps)")

    if not args.keep_frames:
        shutil.rmtree(frames_dir)


if __name__ == "__main__":
    main()
