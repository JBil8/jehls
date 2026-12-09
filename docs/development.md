# Development

## Checks

```bash
git config core.hooksPath .githooks   # one-time per clone: enable the tracked hooks
./ci/checks.sh                        # lint, format, typecheck, fast test suite
./ci/checks.sh --docs                 # the above, plus the strict Sphinx build
./ci/checks.sh --no-sync              # reuse the current .venv instead of `uv sync`
uv run pytest -m slow                 # slow float64 FFT tests (excluded by default)
```

`ci/checks.sh` is the single source of truth for the four checks: neither CI
system repeats the command list. The script pins `JAX_PLATFORM_NAME=cpu` and
`JAX_ENABLE_X64=True` the way the runners do, and mirrors their
`uv sync --locked --group dev` — note that this drops the `cuda12` extra from the
local `.venv`, so re-run `uv sync --extra cuda12` before working on a GPU (the
script prints a reminder when it does this).

The hooks live in the tracked `.githooks/` directory and resolve the virtualenv
relative to the git root, so moving the repository cannot break them:

- `.githooks/pre-commit` runs ruff and the repository-hygiene checks;
- `.githooks/pre-push` refuses to push anything but `main` and `v*` tags to the
  public `github` remote, and rejects force-pushes or deletions there.

Do not run `pre-commit install`: its stock template writes an absolute
interpreter path into `.git/hooks`, and it refuses to run while
`core.hooksPath` is set.

## Continuous integration

- **GitHub Actions** (`.github/workflows/`) is the public CI. `ci.yml` runs
  `./ci/checks.sh` on pull requests, on pushes to `main` and on `v*` tags;
  `docs.yml` builds the docs on pull requests and publishes them to
  <https://JBil8.github.io/jehls/> from `main` and from tags.
- **GitLab at EPFL** (`.gitlab-ci.yml`) runs the same jobs on the authors' own
  CPU-only runner for private development. It is not publicly reachable and is
  not linked from these docs. That runner is a workstation rather than an
  always-on shared one, so pipelines start only on merge requests, on tags and
  on manual web runs: direct pushes to `main` are gated locally by
  `./ci/checks.sh`, and a queued pipeline simply waits until the runner is back
  online. There is no GitLab Pages job: publishing is GitHub's.
- **External contributors**: fork <https://github.com/JBil8/jehls>, branch from
  `main`, and open a pull request. CI and the docs build must be green before
  merge; maintainers merge on GitHub and pull the result back into the private
  development remote.

## Documentation

- Source lives in `docs/`.
- Public objects are rendered by autodoc from their docstrings; new public
  functions should have a Google-style docstring (`Args:`, `Returns:`,
  `Raises:`).
- The API pages use an explicit module list rather than a recursive scan,
  because `src/utils/viz.py` pulls in plotting libraries and is not part of the
  solver.

Build locally with:

```bash
uv sync --group docs
uv run sphinx-build -W --keep-going -b html docs docs/_build/html
```

## Run-identity changes

Adding a config field does not move existing run directories unless you
register it in `src/utils/cli.py`:

1. add the dataclass field (with a default);
2. add it to `SHAPE_HASH_DEPS` / `PATTERN_HASH_DEPS` or to
   `generate_context_aware_hash` if it changes results;
3. add a test when the change is behavioural.

## Adding a shape or pattern

The checklist lives in the `src.geometry` package docstring:

1. enum member (+ any new `ShapeConfig`/`PatternConfig` fields with defaults)
   in `config.py`;
2. evaluator plus registry entry — base `(X, Y, cfg)`, pattern
   `(X, Y, x_local, cfg)`;
3. hash dependencies in `src/utils/cli.py`;
4. tests: `tests/test_geometry.py` golden checksums and registry
   completeness; add a sliding case to `tests/test_sliding_identity.py` if
   the shape moves with `x_shift`;
5. optional inverse-design entry in `optimization/designs.py`.

## Benchmarks

`benchmarks/` holds standalone studies (GMG scaling, Haar dispatch, memory
profiling). They bootstrap their own `sys.path` and are not imported by the
solver.
