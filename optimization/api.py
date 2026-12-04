import inspect
import os

# Force JAX to use 64-bit precision at the environment level before it loads
os.environ["JAX_ENABLE_X64"] = "True"

import jax

from config import (
    GridConfig,
    PatternConfig,
    PhysicsConfig,
    ShapeConfig,
    SimulationConfig,
)
from optimization.designs import DESIGN_REGISTRY, get_design
from optimization.loss import create_loss_function
from optimization.objectives import OBJECTIVE_REGISTRY, get_objective
from optimization.runner import run_single_seed_optimization
from src.physics.initialization import setup_domain
from src.utils.cli import (
    build_config,
    get_parser,
    validate_execution_config,
    validate_optimizer_settings,
)

jax.config.update("jax_enable_x64", True)

# Recorded experiment defaults per scenario. Every entry is overridable from
# the CLI (--design, --objective, --warmup_chunks, --maximize,
# --initial_impact_velocity, --num_steps, --lr).
SCENARIO_DEFAULTS = {
    "impact": {
        "design": "ring_defect",
        "objective": "impact_restitution",
        "objective_params": {"maximize": True},
        "num_steps": 50,
    },
    "tribology": {
        "design": "chevron_texture",
        "objective": "tribology_friction",
        "objective_params": {"warmup_chunks": 14},
        "num_steps": 60,
    },
}
DEFAULT_NUM_STEPS = 60
DEFAULT_LR = 0.1


def add_optimization_args(parser):
    """Adds the inverse-design flags. Only the optimization entry point calls
    this, so the simulation CLI (main.py) stays untouched. Defaults are None
    so that an unset flag can fall back to the scenario defaults."""
    parser.add_argument(
        "--design",
        type=str,
        default=None,
        choices=sorted(DESIGN_REGISTRY),
        help="Design space (bounds + pattern injection)",
    )
    parser.add_argument(
        "--objective",
        type=str,
        default=None,
        choices=sorted(OBJECTIVE_REGISTRY),
        help="Loss objective (init/update/finalize metric triple)",
    )
    parser.add_argument(
        "--warmup_chunks",
        type=int,
        default=None,
        help="Objective param: chunks skipped before accumulation (tribology_friction)",
    )
    parser.add_argument(
        "--maximize",
        type=lambda x: str(x).lower() in ["true", "1", "y", "yes"],
        default=None,
        help="Objective param: negate the metric so it is maximized",
    )
    parser.add_argument(
        "--initial_impact_velocity",
        type=float,
        default=None,
        help="Objective param: reference impact velocity (impact_restitution)",
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        default=None,
        help=f"Optimizer steps (default: scenario default, else {DEFAULT_NUM_STEPS})",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help=f"Optimizer learning rate (default: {DEFAULT_LR})",
    )


def _resolve_design(args):
    """Resolves the design space from the CLI, falling back to the scenario
    default. Returns (bounds, injection_fn, design_name)."""
    scenario_defaults = SCENARIO_DEFAULTS.get(args.scenario, {})
    design_name = args.design or scenario_defaults.get("design")
    if design_name is None:
        raise ValueError(
            f"Scenario '{args.scenario}' has no default design space; pass "
            f"--design explicitly (choices: {sorted(DESIGN_REGISTRY)})"
        )
    bounds, injection_fn = get_design(design_name)
    return bounds, injection_fn, design_name


def _resolve_objective(args):
    """Resolves the objective and its params from the CLI, falling back to the
    scenario defaults. Returns (objective_fns, objective_name, objective_params)."""
    scenario_defaults = SCENARIO_DEFAULTS.get(args.scenario, {})
    objective_name = args.objective or scenario_defaults.get("objective")
    if objective_name is None:
        raise ValueError(
            f"Scenario '{args.scenario}' has no default objective; pass "
            f"--objective explicitly (choices: {sorted(OBJECTIVE_REGISTRY)})"
        )

    # Scenario params belong to the recorded experiment pairing, so they apply
    # whenever the resolved objective matches, even if it was set explicitly
    objective_params = {}
    if scenario_defaults.get("objective") == objective_name:
        objective_params.update(scenario_defaults.get("objective_params", {}))

    cli_params = {
        "warmup_chunks": args.warmup_chunks,
        "maximize": args.maximize,
        "initial_impact_velocity": args.initial_impact_velocity,
    }
    accepted = inspect.signature(OBJECTIVE_REGISTRY[objective_name]).parameters
    objective_params.update(
        {k: v for k, v in cli_params.items() if v is not None and k in accepted}
    )

    objective_fns = get_objective(objective_name, **objective_params)
    return objective_fns, objective_name, objective_params


def _resolve_optimizer_settings(args):
    """Resolves num_steps and lr from the CLI, falling back to the scenario
    default (num_steps) or DEFAULT_LR."""
    scenario_defaults = SCENARIO_DEFAULTS.get(args.scenario, {})
    num_steps = (
        args.num_steps
        if args.num_steps is not None
        else scenario_defaults.get("num_steps", DEFAULT_NUM_STEPS)
    )
    lr = args.lr if args.lr is not None else DEFAULT_LR
    return num_steps, lr


def run_inverse_design(
    bounds=None,
    injection_fn=None,
    objective_fns=None,
    num_steps=None,
    lr=None,
):
    """
    Core API for inverse design. Parses CLI arguments, sets up the physical domain,
    compiles the loss function, and executes the optimization loop.

    Explicitly passed bounds/injection_fn/objective_fns/num_steps/lr take
    precedence over the CLI-resolved values. bounds and injection_fn must be
    passed together or not at all (neither resolves from the CLI).
    """
    parser = get_parser()
    add_optimization_args(parser)
    # parse_known_args lets the user pass custom flags to their script without crashing
    args, _ = parser.parse_known_args()

    if (bounds is None) != (injection_fn is None):
        raise ValueError(
            "bounds and injection_fn must be passed together or not at all; "
            "pass neither to resolve the design space from the CLI"
        )

    resolved_params = {}

    if bounds is None:
        bounds, injection_fn, design_name = _resolve_design(args)
        resolved_params["design"] = design_name

    if objective_fns is None:
        objective_fns, objective_name, objective_params = _resolve_objective(args)
        resolved_params["objective"] = objective_name
        resolved_params.update(
            {f"objective_{k}": v for k, v in objective_params.items()}
        )

    if num_steps is None or lr is None:
        cli_num_steps, cli_lr = _resolve_optimizer_settings(args)
        num_steps = num_steps if num_steps is not None else cli_num_steps
        lr = lr if lr is not None else cli_lr

    print(f"Inverse design setup: {resolved_params} | num_steps={num_steps} | lr={lr}")

    grid_cfg = build_config(args, GridConfig)
    phys_cfg = build_config(args, PhysicsConfig)
    shape_cfg = build_config(args, ShapeConfig)
    pattern_cfg = build_config(args, PatternConfig)
    sim_cfg = build_config(args, SimulationConfig)

    validate_execution_config(grid_cfg, phys_cfg, shape_cfg, pattern_cfg, sim_cfg)
    validate_optimizer_settings(num_steps, lr, args.warmup_chunks)

    if sim_cfg.count_iterations:
        raise ValueError(
            "count_iterations is incompatible with inverse design: cg_diagnostic "
            "is not reverse-mode differentiable (stock cg's implicit-diff VJP "
            "is what keeps the AD loss working)"
        )

    x, X, Y, base_shape, static_shape, k_fft = setup_domain(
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
        bounds_dict=bounds,
        injection_fn=injection_fn,
        objective_fns=objective_fns,
    )

    run_single_seed_optimization(
        loss_fn, bounds, num_steps=num_steps, lr=lr, extra_params=resolved_params
    )
