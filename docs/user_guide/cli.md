# Command line reference

The parser is generated from the config dataclasses, so every field of
{class}`config.GridConfig`, {class}`config.PhysicsConfig`,
{class}`config.ShapeConfig`, {class}`config.PatternConfig` and
{class}`config.SimulationConfig` is available as a flag. The page below is
rendered from the live parser, so it always matches the code.

```{eval-rst}
.. argparse::
   :module: src.utils.cli
   :func: get_parser
   :prog: python main.py
   :nodefaultconst:
```

## Run identity and output directory

Runs land in `{base_dir}/{scenario}/run_{hash}`. The hash is an MD5 over a
**curated subset** of result-affecting values (`generate_context_aware_hash`):

- always: `N`, `L`, `dt`, `stokes`, `scheme`, `scenario`, `shape_type`;
- per scheme: `prescribed_v`, `mass`, `target_load` (as applicable);
- per scenario: `initial_gap`, `beta_sliding`, `thermal_factor`;
- shape fields listed in `SHAPE_HASH_DEPS`;
- roughness amplitude, and the seed when it is not the default;
- `use_cavitation` when enabled;
- pattern type and the fields listed in `PATTERN_HASH_DEPS`.

Deliberately **not** hashed:

| Flag | Why |
|---|---|
| `--chunk_size`, `--grid_save_interval` | output cadence only |
| `--count_iterations` | diagnostics; identical solutions |
| `--batch_solves` | performance-only |
| `--debug_nans` | result-neutral NaN trap |
| `--haar_margin` | preconditioner-side only |

These runs share a run directory on purpose. Never add a new
result-affecting parameter to the dataclass without registering it in the hash
dependency maps in `src/utils/cli.py`.

## Overwriting

The simulation refuses to reuse a directory that already contains `data.h5`
or `config.txt`:

```text
Refusing to overwrite existing run directory ... Pass --overwrite to replace it.
```

Readers (`viz.py`, analysis scripts) resolve the same directory but never
require it to be fresh.

## Diagnostics

- `--count_iterations True` records `n_iter_p0`, `n_iter_pV` and `converged`
  in the HDF5 scalars. It swaps in `cg_diagnostic`, which has no
  implicit-diff VJP, so it is rejected by inverse design.
- `--batch_solves True` maps the two CG lanes onto one batched loop. It is
  performance-only and measured slower on H100 at `N=1024`; under
  `--batch_solves` both branches of the per-level smoother dispatch are
  evaluated, so it cannot save the dispatch cost.
- `--profile True` writes TensorBoard traces to `--profile_dir`.

## Validation

Field-level invariants live in each dataclass `__post_init__`; cross-field
execution constraints live in `validate_execution_config`:

- `chunk_size` must divide `NT_total` (otherwise steps are silently dropped);
- `N` must be divisible by the multigrid restriction stride
  (`get_multigrid_levels`).
