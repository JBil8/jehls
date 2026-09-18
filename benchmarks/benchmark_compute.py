import argparse
import os
import time

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def run_compute_bench(N: int, device_type: str, out_file: str):
    try:
        device = jax.devices(device_type)[0]
    except RuntimeError:
        print(f"Error: {device_type.upper()} not found.")
        return

    threads = (
        os.environ.get("OMP_NUM_THREADS", "N/A") if device_type == "cpu" else "N/A"
    )

    with jax.default_device(device):
        # Create two large matrices
        key = jax.random.PRNGKey(0)
        A = jax.random.normal(key, (N, N))
        B = jax.random.normal(key, (N, N))

        @jax.jit
        def heavy_compute(a, b):
            # Dense GEMM: O(N^3) compute vs O(N^2) memory
            return jnp.matmul(a, b)

        # Warm-up
        _ = heavy_compute(A, B)
        jax.block_until_ready(_)

        # Timing
        runs = 20
        start = time.perf_counter()
        for _ in range(runs):
            out = heavy_compute(A, B)
            jax.block_until_ready(out)
        end = time.perf_counter()

        avg_time = (end - start) / runs

        print(
            f"{device_type.upper():<5} | N={N:<5} | Threads: {threads:<3}"
            f" | {avg_time:.4f} s"
        )

        file_exists = os.path.isfile(out_file)
        with open(out_file, "a") as f:
            if not file_exists:
                f.write("Device,N,Threads,Time_s\n")
            f.write(f"{device_type.upper()},{N},{threads},{avg_time:.6f}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute-bound scaling test.")
    parser.add_argument("--N", type=int, default=4096, help="Matrix dimension N")
    parser.add_argument("--device", type=str, choices=["cpu", "gpu"], required=True)
    parser.add_argument("--out", type=str, required=True, help="Output CSV path")
    args = parser.parse_args()

    run_compute_bench(args.N, args.device, args.out)
