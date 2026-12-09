# Installation

## Requirements

- Linux x86_64, Python 3.12.
- [uv](https://docs.astral.sh/uv/) for environment management.
- CPU-only is sufficient for the test suite and small cases.
- Production runs require a GPU which does not throttle FP64 :
 an H100 is recommended.

The tested environment is pinned in `uv.lock`; that file is the source of
truth for reproducible runs.

## Environment

```bash
git clone https://github.com/JBil8/jehls.git
cd jehls
uv sync                  # CPU-only environment (tests, small runs)
uv sync --extra cuda12   # CUDA 12 JAX wheels
```

JEHLS is an application, not a pip-installable package: clone the repository,
create the environment with `uv sync`, and run the entry points with `uv run`
(for reproducible runs use `uv sync --locked`).

Do not load system CUDA modules when using the `cuda12` extra;
`LD_LIBRARY_PATH` collisions break the bundled wheels.

The GitHub repository is the canonical public source: report bugs and open pull
requests at <https://github.com/JBil8/jehls/issues>.

## Environment variables

The entry points set these themselves, but they matter when importing modules
directly or running from a fresh shell:

```bash
export JAX_ENABLE_X64=True              # the model is float64-only
export JAX_PLATFORM_NAME=cpu            # tests and docs
export XLA_PYTHON_CLIENT_PREALLOCATE=false   # local one-off GPU runs
```

`JAX_ENABLE_X64` must be set **before** `import jax`. The entry points
(`main.py`, `optimize.py`, every benchmark driver) do this inline; the docs
configuration does the same before autodoc imports anything.

## Building these docs

The documentation uses Sphinx, furo and autodoc:

```bash
uv sync --group docs
uv run sphinx-build -W --keep-going -b html docs docs/_build/html
```

Open `docs/_build/html/index.html`, or serve with autoreload while editing:

```bash
uv run sphinx-build -b html docs docs/_build/html
uv run python -m http.server -d docs/_build/html 8000
```
