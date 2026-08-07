import time

import jax
import jax.numpy as jnp
import optax

from config import (
    GridConfig,
    PatternConfig,
    PhysicsConfig,
    ShapeConfig,
    SimulationConfig,
)
from optimization.bounds import get_bounded_params
from optimization.loss import create_loss_function
from src.physics.elasticity import precompute_elastic_kernels
from src.physics.shapes import apply_roughness, generate_base_shape
from src.utils.cli import build_config, get_parser

jax.config.update("jax_enable_x64", True)


def main():
    print("Setting up Inverse Design Optimization...")

    parser = get_parser()
    args = parser.parse_args()

    grid_cfg = build_config(args, GridConfig)
    phys_cfg = build_config(args, PhysicsConfig)
    shape_cfg = build_config(args, ShapeConfig)
    pattern_cfg = build_config(args, PatternConfig)
    sim_cfg = build_config(args, SimulationConfig)

    x = (
        jnp.linspace(-grid_cfg.L / 2, grid_cfg.L / 2, grid_cfg.N, endpoint=False)
        + grid_cfg.dx / 2
    )
    X, Y = jnp.meshgrid(x, x, indexing="ij")

    base_shape = generate_base_shape(X, Y, shape_cfg)
    static_shape = apply_roughness(base_shape, X, Y, shape_cfg)
    K_fft = precompute_elastic_kernels(grid_cfg.N, grid_cfg.dx)

    # Initialize optimizer variables around 0.0 (middle of the sigmoid bounds)
    opt_vars = {
        "raw_amplitude": jnp.array(0.0),
        "raw_wavelength": jnp.array(0.0),
        "raw_phase_shift": jnp.array(0.0),
    }

    # Use Adam optimizer with a robust learning rate
    optimizer = optax.adam(learning_rate=0.05)
    opt_state = optimizer.init(opt_vars)

    # Create and compile the Value and Gradient function
    loss_fn = create_loss_function(
        X,
        Y,
        static_shape,
        K_fft,
        phys_cfg,
        grid_cfg,
        sim_cfg,
        pattern_cfg,
        shape_cfg,
    )
    grad_fn = jax.jit(jax.value_and_grad(loss_fn))

    print("--- Compiling autodiff graph ---")
    _ = grad_fn(opt_vars)  # Trigger compilation
    jax.block_until_ready(_)

    # Run the Optimization Loop
    print("\n--- Starting Optimization ---")
    for step in range(30):
        t0 = time.time()

        # Forward pass (Physics) + Backward pass (Adjoint Gradients)
        loss_val, grads = grad_fn(opt_vars)

        # Apply gradients
        updates, opt_state = optimizer.update(grads, opt_state)
        opt_vars = optax.apply_updates(opt_vars, updates)

        # Print physical parameters
        phys_params = get_bounded_params(opt_vars)
        t1 = time.time()

        print(
            f"Step {step:03d} | Rebound Velocity: {loss_val:.5f} | "
            f"Amp: {phys_params['amplitude']:.4f}, Wave: {phys_params['wavelength']:.4f}, Phase: {phys_params['phase_shift']:.4f} | "
            f"Time: {t1 - t0:.2f}s"
        )

        # Stop if we've successfully killed the rebound
        if loss_val <= 0.0:
            print("Optimal dead-drop surface achieved!")
            break


if __name__ == "__main__":
    main()
