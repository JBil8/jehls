# Development

## Checks

```bash
git config core.hooksPath .githooks   # one-time per clone: enable the commit hook
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest               # fast suite; slow FP64 FFT tests are excluded
uv run pytest -m slow       # slow float64 FFT tests
```

The commit hook lives in the tracked `.githooks/pre-commit` and resolves the
virtualenv relative to the git root, so moving the repository cannot break it.
Do not run `pre-commit install`: its stock template writes an absolute
interpreter path into `.git/hooks`, and it refuses to run while
`core.hooksPath` is set.

CI runs lint, typecheck and the fast suite on merge requests and on the
default branch, CPU-only (`.gitlab-ci.yml`, mirroring
`.github/workflows/ci.yml`). The docs build is a separate job.

## Documentation

- Source lives in `docs/`.
- Public objects are rendered by autodoc from their docstrings; new public
  functions should have a Google-style docstring (`Args:`, `Returns:`,
  `Raises:`).
- The API pages use an explicit module list rather than a recursive scan,
  because `src/utils/viz.py` pulls in plotting libraries and is not part of the
  solver. The optional PyVista rendering layer (`src/utils/render.py`,
  `src/utils/animate.py`) is not tracked in this repository.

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
