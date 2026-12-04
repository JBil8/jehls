import os
import sys
from dataclasses import replace

# JAX reads the precision flag at import time; set it before ``import jax`` so
# ``src.constants`` builds float64 arrays (see docs/design/gotchas.rst).
os.environ.setdefault("JAX_ENABLE_X64", "True")

# Allow running this file directly from any directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp

from config import (
    GridConfig,
    PatternConfig,
    PatternType,
    PhysicsConfig,
    ShapeConfig,
    SimulationConfig,
)
from optimization.loss import create_loss_function
from optimization.objectives import get_impact_restitution_objective
from src.physics.initialization import setup_domain
from src.utils.cli import build_config, get_parser

jax.config.update("jax_enable_x64", True)

BOUNDS = {"pattern_amp": (0.0, 0.1)}
MIB = 1024**2


def injection_fn(bounded_params, phys_cfg, grid_cfg, sim_cfg, pattern_cfg, shape_cfg):
    """Single-variable injection mirroring optimize.py / benchmark_opt.py."""
    updated_pattern = replace(
        pattern_cfg,
        pattern_enable=True,
        pattern_type=PatternType.CHEVRON,
        pattern_amp=bounded_params["pattern_amp"],
    )

    # Prevent interpenetration: raise the starting gap if the pattern protrudes upwards
    safe_gap = sim_cfg.initial_gap + jnp.maximum(0.0, bounded_params["pattern_amp"])
    updated_sim = replace(sim_cfg, initial_gap=safe_gap)

    return phys_cfg, grid_cfg, updated_sim, updated_pattern, shape_cfg


def fmt_mib(num_bytes):
    return f"{num_bytes / MIB:8.1f}"


def device_peak_mib():
    try:
        stats = jax.local_devices()[0].memory_stats()
    except Exception:
        return None
    if stats is None:
        return None
    peak = stats.get("peak_bytes_in_use")
    return None if peak is None else peak / MIB


def compile_and_run(part, loss_fn, opt_vars, num_steps):
    if part == "fwd":
        call = jax.jit(loss_fn)
    else:
        call = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))

    # Compile without executing; the peak VRAM of the whole program is set here
    exe = call.lower(opt_vars).compile()

    # Buffer assignment is compile-time deterministic: report it before any
    # execution so a top-end OOM still prints the program-level temp
    mem = exe.memory_analysis()
    print(
        f"{part:>4} | {fmt_mib(mem.temp_size_in_bytes)}    |"
        f" {fmt_mib(mem.argument_size_in_bytes)}      |"
        f" {fmt_mib(mem.output_size_in_bytes)}     | (post-compile)",
        flush=True,
    )

    last_loss = None
    for _ in range(num_steps):
        result = call(opt_vars)
        jax.block_until_ready(result)
        if part == "grad":
            (loss, _history), grads = result
            last_loss = float(loss)
            finite = all(bool(jnp.isfinite(g)) for g in grads.values())
        else:
            loss, _history = result
            last_loss = float(loss)
            finite = bool(jnp.isfinite(last_loss))

    return {
        "temp": mem.temp_size_in_bytes,
        "args": mem.argument_size_in_bytes,
        "out": mem.output_size_in_bytes,
        "device_peak": device_peak_mib(),
        "loss": last_loss,
        "finite": finite,
    }


def main():
    parser = get_parser()
    # parse_known_args lets the profiler pass extra flags without crashing
    parser.add_argument("--num_steps", type=int, default=1, help="Execution passes")
    parser.add_argument(
        "--part",
        choices=["fwd", "grad", "both"],
        default="both",
        help="fwd/grad measure one program per process (clean nvidia-smi peak);"
        " both runs in one process so device peak is cumulative",
    )
    args, _ = parser.parse_known_args()

    grid_cfg = build_config(args, GridConfig)
    phys_cfg = build_config(args, PhysicsConfig)
    shape_cfg = build_config(args, ShapeConfig)
    pattern_cfg = build_config(args, PatternConfig)
    sim_cfg = build_config(args, SimulationConfig)

    _x, X, Y, _base_shape, static_shape, k_fft = setup_domain(
        grid_cfg, shape_cfg, jax.random.PRNGKey(0)
    )

    loss_fn = create_loss_function(
        X,
        Y,
        static_shape,
        k_fft,
        base_phys_cfg=phys_cfg,
        base_grid_cfg=grid_cfg,
        base_sim_cfg=sim_cfg,
        base_pattern_cfg=pattern_cfg,
        base_shape_cfg=shape_cfg,
        bounds_dict=BOUNDS,
        injection_fn=injection_fn,
        objective_fns=get_impact_restitution_objective(initial_impact_velocity=-1.0),
    )

    opt_vars = {k: jnp.array(0.0) for k in BOUNDS}
    parts = ["fwd", "grad"] if args.part == "both" else [args.part]

    print("part | XLA temp (MiB) | XLA args (MiB) | XLA out (MiB) | dev peak (MiB)")
    print("------------------------------------------------------------------")

    summaries = {}
    for part in parts:
        summary = compile_and_run(part, loss_fn, opt_vars, args.num_steps)
        summaries[part] = summary
        peak = summary["device_peak"]
        peak_str = "n/a" if peak is None else f"{peak:8.1f}"
        print(
            f"{part:>4} | {fmt_mib(summary['temp'])}    |"
            f" {fmt_mib(summary['args'])}      | {fmt_mib(summary['out'])}     |"
            f" {peak_str} | loss={summary['loss']:.6f}"
            f" finite={summary['finite']}"
        )

    if len(parts) == 2:
        ratio = summaries["grad"]["temp"] / summaries["fwd"]["temp"]
        print(f"grad/fwd XLA temp ratio: {ratio:.2f}")


if __name__ == "__main__":
    main()
