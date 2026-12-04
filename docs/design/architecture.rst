Design notes: architecture
==========================

Module map
----------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Path
     - Role
   * - ``config.py``
     - Frozen dataclasses registered as JAX pytrees, plus the enums that
       select behaviour. The CLI is generated from these fields.
   * - ``main.py``
     - Simulation entry point: CLI → eager initialization → jitted chunk loop
       → direct-to-disk HDF5.
   * - ``optimize.py``
     - Inverse-design entry point: gradients through the full simulation.
   * - ``src/state.py``
     - ``SimulationState`` (flax struct) and ``ChunkHistory`` (per-step
       diagnostics).
   * - ``src/physics/engine.py``
     - ``make_chunk_step``: the ``lax.scan`` body jitted by ``main.py``.
   * - ``src/physics/initialization.py``
     - Startup ramps (``get_initialization_arrays``) and the eager
       initialization loop.
   * - ``src/physics/elasticity.py``
     - FFT Boussinesq convolution and the scalar stiffness kernels.
   * - ``src/physics/lubrication.py``
     - Reynolds operator pieces: faces, divergence, Couette, tangential
       forces, conductivity hierarchy.
   * - ``src/physics/residuals.py``
     - ``apply_linear_operator`` and ``build_rhs`` (the linear system).
   * - ``src/solvers/linear.py``
     - Multigrid-preconditioned CG, the two-lane pressure split, the
       per-level smoother dispatch.
   * - ``src/solvers/krylov_diagnostics.py``
     - Diagnostic CG with per-solve iteration counts (forward-only).
   * - ``src/geometry/``
     - Base shapes, sliding/Eulerian patterns, fractal roughness, dispatched
       through ``BASE_SHAPE_REGISTRY`` / ``PATTERN_REGISTRY``.
   * - ``src/utils/cli.py``
     - Parser generation, run-identity hash, config validation.
   * - ``src/utils/io.py``
     - ``StateRecorder`` (HDF5 streaming) and provenance metadata.
   * - ``src/utils/viz.py``
     - Run-directory resolution and plotting (not part of the solver).
   * - ``optimization/``
     - Design spaces, bounds, objectives, loss, MLflow runner.
   * - ``benchmarks/``, ``scripts/``
     - Standalone studies and analysis utilities; not imported by the solver.

Data flow
---------

1. ``main.py`` parses the CLI into the five config dataclasses and validates
   cross-field invariants.
2. ``setup_domain`` builds ``x``, ``X``, ``Y``, the static topography and the
   fine-grid FFT kernel.
3. The dense coarsest-grid elastic matrix is built once per run.
4. ``run_initialization_phase`` runs ``NT_ini`` eager steps along the
   scenario's startup ramp.
5. ``make_chunk_step`` is jitted and lowered once; the loop dispatches chunks,
   records scalars/snapshots, and stops early on NaN or inertial rebound.

Config objects as pytrees
-------------------------

Each config class is decorated with ``@pytree_config(static_fields=...)``.
Static fields become ``aux_data``; every other field is a dynamic child. That
is why, for example, ``GridConfig.N`` recompiles the solver while ``L`` does
not, and why a traced ``PatternConfig`` can flow into ``compute_dynamic_shape``
with exact gradients.

State and history
-----------------

``SimulationState`` carries the fields that persist between steps: ``p``,
``p_sq`` (the squeeze-mode pressure kept for warm starts), ``w``, ``h``, the
rigid-body ``D``/``V``, time, step count and the tangential forces.

``ChunkHistory`` carries only per-step diagnostics. ``lax.scan`` stacks them
along axis 0, and ``StateRecorder`` streams them out in chunk-sized blocks.

Hashing and reproducibility
---------------------------

The run directory is ``{base_dir}/{scenario}/run_{hash}``. The hash covers a
curated subset of result-affecting values only, so adding a config field
never moves existing runs. Provenance stored in every ``data.h5`` includes
the git SHA, dirty flag and lockfile hash.

Extending the code
------------------

- **New shape or pattern**: follow the checklist in the
  ``src.geometry`` package docstring: enum member, evaluator plus registry
  entry, hash dependency entry, tests.
- **New solver option**: add the dataclass field with a default, decide
  static vs dynamic, and add it to the hash map if it changes results.
- **New recorder dataset**: bump ``HDF5_SCHEMA_VERSION`` and update
  :doc:`../user_guide/output_format`.
