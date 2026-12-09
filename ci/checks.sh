#!/usr/bin/env bash
# Single source of truth for the checks that gate every change.
#
# The four jobs of the private GitLab pipeline (.gitlab-ci.yml) and the public
# GitHub Actions workflows (.github/workflows/) all run this script, so a green
# local run means a green pipeline. Do not duplicate the commands elsewhere.
#
#     ./ci/checks.sh              # lint, format, typecheck, fast test suite
#     ./ci/checks.sh --docs       # the above, plus the strict Sphinx build
#     ./ci/checks.sh --docs-only  # just the strict Sphinx build (used by docs.yml)
#     ./ci/checks.sh --no-sync    # reuse the current .venv instead of `uv sync`
#
# The environment is pinned CPU-only, exactly like the runners: the suite must
# not depend on a local GPU, and sphinx imports JAX through autodoc.
set -euo pipefail

usage() {
    sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
}

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

run_checks=true
run_docs=false
sync=true

for arg in "$@"; do
    case "$arg" in
        --docs) run_docs=true ;;
        --docs-only) run_docs=true; run_checks=false ;;
        --no-sync) sync=false ;;
        -h | --help) usage; exit 0 ;;
        *)
            echo "unknown argument: $arg" >&2
            usage >&2
            exit 2
            ;;
    esac
done

export JAX_PLATFORM_NAME="${JAX_PLATFORM_NAME:-cpu}"
export JAX_ENABLE_X64="${JAX_ENABLE_X64:-True}"

if [[ "$sync" == true ]]; then
    groups=(--group dev)
    if [[ "$run_checks" == false ]]; then
        groups=(--no-dev)
    fi
    if [[ "$run_docs" == true ]]; then
        groups+=(--group docs)
    fi

    # `uv sync` installs exactly the requested groups: the local `cuda12` extra
    # (and any other extra) is *removed* from .venv. Say so instead of leaving
    # a silently CPU-only environment behind.
    had_cuda=false
    if [[ -d .venv/lib/python3.12/site-packages/nvidia ]]; then
        had_cuda=true
    fi

    uv sync --locked "${groups[@]}"

    if [[ "$had_cuda" == true && ! -d .venv/lib/python3.12/site-packages/nvidia ]]; then
        echo "note: 'uv sync' dropped the cuda12 extra; restore it with" >&2
        echo "      'uv sync --extra cuda12' before running on a GPU." >&2
    fi
fi

if [[ "$run_checks" == true ]]; then
    echo "==> ruff check"
    uv run --no-sync ruff check .
    echo "==> ruff format --check"
    uv run --no-sync ruff format --check .
    echo "==> pyright"
    uv run --no-sync pyright
    echo "==> pytest -n auto"
    uv run --no-sync pytest -n auto
fi

if [[ "$run_docs" == true ]]; then
    echo "==> sphinx-build"
    uv run --no-sync sphinx-build -W --keep-going -b html docs docs/_build/html
fi
