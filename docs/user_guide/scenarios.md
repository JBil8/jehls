# Scenarios and schemes

`--scenario` is required. It selects the startup ramp and the per-scenario
defaults for inverse design; the physics itself is chosen by the config flags.

| Scenario | Purpose |
|---|---|
| `impact` | Normal/oblique approach, rebound and restitution |
| `tribology` | Load-controlled sliding contact with optional topography |
| `leidenfrost` | Thermal/levitation variant |
| `adhesion` | Pull-off/adhesion force curves |
| `steady_sliding` | Steady-state indentation and sliding |

## Startup ramps

The initialization phase (`src/physics/initialization.py`) runs `NT_ini`
eager steps before the jitted chunk loop. It exists so the pressure and
elastic fields start from a physically consistent state instead of a step
change.

| Scenario | Gap | Load | Sliding |
|---|---|---|---|
| `impact` | closes from `initial_gap` (+ roughness buffer) while `v` ramps 0 → -1 | none | ramps from 0 to `beta_sliding` |
| `tribology`, `leidenfrost` | constant `initial_gap` | ramps 0 → `target_load` over the first half | ramps 0 → `beta_sliding` over the second half |
| `adhesion` | constant `initial_gap` | none | none |
| `steady_sliding` | ramps to the steady indentation `D = -1` | none | ramps 0 → `beta_sliding` |

During initialization the `inertial` scheme is downgraded to
`prescribed` kinematics (except under `load_control`), so the pressure matches
the prescribed `d_ini`/`v_ini` ramps rather than the implicit rigid-body
update.

## Integration schemes

| `--scheme` | Velocity update |
|---|---|
| `inertial` | Implicit second-order rigid-body dynamics, `M dv/dt = ∫p dA - F_ext` |
| `load_control` | Quasi-static velocity chosen so `∫p dA = target_load` |
| `prescribed` | Velocity fixed at `prescribed_v` |

`inertial` and `load_control` each solve two CG systems per step and
superpose `p = p0 + V·pV`; `prescribed` solves one. See
{doc}`../theory/formulation` for the algebra.

## Common flag combinations

```bash
# Sliding tribology with a stationary Zernike pocket
uv run python main.py --scenario tribology --scheme load_control \
    --pattern_enable True --pattern_type zernike_slider \
    --zernike_coeffs 0.2,0,0,0,0,0,0,0,0,0,0,0

# Fractal roughness on an impacting indenter
uv run python main.py --scenario impact --scheme inertial \
    --add_roughness True --roughness_amp 0.002 --seed 7

# Half-Sommerfeld cavitation (prescribed kinematics only)
uv run python main.py --scenario steady_sliding --scheme prescribed \
    --prescribed_v -0.1 --use_cavitation True
```

:::{warning}
`--use_cavitation` is mathematically incompatible with the pressure splitting
used by `load_control` and `inertial`; `solve_pressure` raises immediately.
:::

## Topography patterns

Patterns are selected with `--pattern_enable True --pattern_type <name>`.
See {class}`config.PatternType` for the families and
{mod}`src.geometry.patterns` for the evaluators.

Sliding patterns (`wavy_ridge`, `chevron`, `ring_defect`, `spiral`) move with
the surface and therefore depend on `x_shift`; the gap update and the
Reynolds balance carry the exact within-step increment `delta_s`.
`gaussian_defect` and `zernike_slider` are Eulerian: they are built from the
raw `X`, `Y` grid and do not slide.
