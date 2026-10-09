"""Inverse-design entry point. The design space (--design) and objective
(--objective) are selected from the CLI with per-scenario defaults recorded in
optimization/api.py SCENARIO_DEFAULTS; run `uv run python optimize.py -h` for
the available flags."""

from optimization.api import run_inverse_design

if __name__ == "__main__":
    run_inverse_design()
