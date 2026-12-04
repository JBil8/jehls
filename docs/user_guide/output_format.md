# Output format (`data.h5`)

`StateRecorder` writes one HDF5 file per run. The layout is versioned by
`HDF5_SCHEMA_VERSION` (currently `"1"`); bump it whenever the layout or the
attribute contract changes.

## Datasets

| Dataset | Shape | Notes |
|---|---|---|
| `x_grid` | `(N,)` | Cell-centre coordinates along one axis |
| `time` | `(n_steps,)` | Time at the end of each step |
| `D` | `(n_steps,)` | Rigid-body separation at the start of the step |
| `V` | `(n_steps,)` | Velocity after the step |
| `Force` | `(n_steps,)` | Integrated normal load |
| `Fx`, `Fy` | `(n_steps,)` | Tangential forces |
| `h_central` | `(n_steps,)` | Gap at the grid centre |
| `h_minimum` | `(n_steps,)` | Minimum gap |
| `residual` | `(n_steps,)` | Relative residual of the pressure solve |
| `x_shift` | `(n_steps,)` | Cumulative sliding distance |
| `n_iter_p0`, `n_iter_pV` | `(n_steps,)` | CG iterations, `-1` unless `--count_iterations` |
| `converged` | `(n_steps,)` | Both solves converged, `-1` unless `--count_iterations` |
| `p_snapshots` | `(n_snapshots, N, N)` | Pressure snapshots, gzip, one chunk per snapshot |
| `h_snapshots` | `(n_snapshots, N, N)` | Gap snapshots, gzip, one chunk per snapshot |

Snapshots are written every `grid_save_interval` chunks (and on the last
chunk). Map a snapshot to the scalar timeline by its index times the stride,
or compare `time` entries directly.

## Buffering

Scalar rows are buffered in host memory and flushed every
`SCALAR_FLUSH_EVERY = 20` chunks, plus a final flush in `finalize()`. A hard
crash loses at most 20 chunks of scalars. Grid snapshots are written
immediately, so a crashed run may contain snapshots whose scalar rows were
never flushed.

## Config attributes

Every field of the five config dataclasses is stored as a flat attribute
prefixed `grid_`, `phys_`, `shape_`, `pattern_` or `sim_`. Enums are stored by
value; `None` values are skipped (h5py cannot store them). Reconstruct a
config with {func}`src.utils.cli.config_from_attrs`, which falls back to
dataclass defaults for missing keys and ignores unknown keys.

## Provenance attributes

| Attribute | Meaning |
|---|---|
| `schema_version` | HDF5 layout version |
| `created_utc` | ISO-8601 creation timestamp |
| `python_version`, `sys_platform` | Interpreter |
| `jax_version`, `numpy_version` | Array stack |
| `jax_backend`, `device_kind` | Backend and device reported by JAX |
| `git_sha`, `git_dirty` | Checkout state at run time |
| `uv_lock_sha256` | Hash of the lockfile |
| `mode` | Integration scheme value |

The git and lockfile fields are best-effort: they are empty when git or the
lockfile is unavailable, and provenance never fails a run.
