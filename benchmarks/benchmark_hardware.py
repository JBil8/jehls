import argparse
import os
import sys
import time

# JAX reads the precision flag at import time; set it before ``import jax`` so
# ``src.constants`` builds float64 arrays (see docs/design/gotchas.rst).
os.environ.setdefault("JAX_ENABLE_X64", "True")

import jax
import jax.numpy as jnp

# Allow running this file directly from any directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import GridConfig, IntegrationScheme, PhysicsConfig
from src.physics.elasticity import precompute_elastic_kernels
from src.solvers.linear import solve_pressure

jax.config.update("jax_enable_x64", True)


def run_benchmark(N: int, device_type: str, out_file: str):
    # Force exactly maxiter iterations
    max_iter = 50
    tol = 1e-32
    runs_per_size = 5

    try:
        device = jax.devices(device_type)[0]
    except RuntimeError:
        print(f"Error: {device_type.upper()} not found.")
        return

    # Extract thread count if on CPU
    threads = (
        os.environ.get("OMP_NUM_THREADS", "N/A") if device_type == "cpu" else "N/A"
    )

    with jax.default_device(device):
        dx = 4.0 / N
        k_fft = precompute_elastic_kernels(N, dx)

        p_guess = jnp.zeros((N, N))
        w_old = jnp.zeros((N, N))
        h_old = jnp.ones((N, N)) * 0.1

        cfg = PhysicsConfig(scheme=IntegrationScheme.PRESCRIBED_KINEMATICS)
        grid_cfg = GridConfig(N=N, L=4.0)

        # Warm-up
        _ = solve_pressure(
            p_guess,
            w_old,
            h_old,
            h_old,
            -1.0,
            k_fft,
            0.0005,
            dx,
            1000.0,
            0.0,
            cfg,
            grid_cfg,
            tol=tol,
            maxiter=max_iter,
        )
        jax.block_until_ready(_)

        # Timing
        start = time.perf_counter()
        for _ in range(runs_per_size):
            out = solve_pressure(
                p_guess,
                w_old,
                h_old,
                h_old,
                -1.0,
                k_fft,
                0.0005,
                dx,
                1000.0,
                0.0,
                cfg,
                grid_cfg,
                tol=tol,
                maxiter=max_iter,
            )
            jax.block_until_ready(out)
        end = time.perf_counter()

        avg_time = (end - start) / runs_per_size

        # Log to terminal
        print(
            f"{device_type.upper():<5} | {N:<4}x{N:<4} | Threads: {threads:<3}"
            f" | {avg_time:.4f} s"
        )

        # Append to file
        file_exists = os.path.isfile(out_file)
        with open(out_file, "a") as f:
            if not file_exists:
                f.write("Device,N,Threads,Time_s\n")
            f.write(f"{device_type.upper()},{N},{threads},{avg_time:.6f}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark hardware performance.")
    parser.add_argument("--N", type=int, required=True, help="Grid size (N)")
    parser.add_argument("--device", type=str, choices=["cpu", "gpu"], required=True)
    parser.add_argument("--out", type=str, required=True, help="Output CSV file path")
    args = parser.parse_args()

    run_benchmark(args.N, args.device, args.out)
