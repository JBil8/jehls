Design notes: invariants and gotchas
====================================

These are the non-obvious rules that keep results reproducible and the solver
memory-safe. They are the ones most likely to be broken by a well-meaning
refactor.

Run identity
------------

- The run-directory hash is **curated**, not derived from the dataclasses.
  Add result-affecting fields to ``SHAPE_HASH_DEPS`` /
  ``PATTERN_HASH_DEPS`` or to ``generate_context_aware_hash``; never derive
  the map from ``fields(...)``, or every existing run directory moves.
- Some flags are deliberately unhashed: ``--chunk_size``,
  ``--grid_save_interval``, ``--debug_nans``, ``--count_iterations``,
  ``--batch_solves``, ``--haar_margin``. Runs differing only in these share a
  directory on purpose.

Float64
-------

- The model is float64-only. ``src/__init__.py`` sets
  ``JAX_ENABLE_X64`` (via ``setdefault``) so importing a solver module directly
  is already safe; entry points still set
  ``os.environ["JAX_ENABLE_X64"] = "True"`` before ``import jax`` and
  ``jax.config.update("jax_enable_x64", True)`` afterwards. Do both when
  adding a new entry point.
- ``src/constants.py`` builds ``jnp`` arrays at import time, so the setting
  must be live *before* the first import of any solver module. The docs
  ``conf.py`` does this for autodoc; ``tests/test_constants.py`` guards it in
  a fresh process.

Config objects
--------------

- Static config fields are pytree ``aux_data``. Changing one recompiles;
  changing a dynamic field does not. Do not move a field between the two
  classes without checking `jit` cache behaviour.
- ``compute_dynamic_shape`` has ``static_argnums=(4,)`` on purpose. Under the
  outer-jitted optimization loss JAX inlines the inner jit, so traced
  ``PatternConfig`` fields still produce exact gradients. Do not "fix" it.

Chunk loop and memory
---------------------

- ``make_chunk_step`` must keep ``X``, ``Y``, ``static_shape``, ``k_fft`` and
  ``dense_elastic_matrix`` as **runtime arguments**. Closing over them bakes
  the arrays into the compiled program: at ``N=16384`` that double-stores
  ~11 GB and inflates host-side lowering until the job hits a cgroup limit.
- Build the step-invariant coarsest elastic matrix with
  :func:`src.solvers.linear.build_coarsest_preconditioner` instead of
  repeating the level arithmetic; the simulation, the initialization phase,
  the inverse-design loss and ``solve_pressure``'s fallback all share it.
- A ``cgroup OOM`` in ``run.err`` with no Python traceback is host RAM
  (lowering), not VRAM.

Recorder
--------

- Scalar rows are buffered and flushed every 20 chunks. A crash loses at most
  20 chunks of scalars; grid snapshots are written immediately, so a crashed
  file can contain snapshots without matching scalar rows.
- Snapshot datasets are explicitly chunked ``(1, N, N)``. Letting h5py
  auto-chunk the extensible gzip datasets makes every append rewrite partial
  chunks (measured minutes-level overhead at ``N=1024``).
- ``main.py`` calls ``jax.block_until_ready`` before starting the I/O timer;
  without it, async dispatch hides compute time inside the recorder.

Schemes and solvers
-------------------

- ``load_control`` and ``inertial`` solve two CG systems per step and
  superpose. ``p_sq`` stores ``pV``; the previous base pressure is recovered
  as ``p - V pV``. Do not feed the total pressure as the ``p0`` guess.
- Cavitation (half-Sommerfeld) is incompatible with the split-pressure
  schemes; ``solve_pressure`` raises.
- During initialization, ``inertial`` is downgraded to prescribed kinematics
  (except under ``load_control``), otherwise the pressure would disagree with
  the prescribed ``d_ini``/``v_ini`` ramps.
- The per-level Haar dispatch (and the optional ``--smoother_stencil_*``
  experiments) is **preconditioner-side only**: it changes iteration counts,
  never converged solutions. Do not fold it into the run hash.
- Under ``--batch_solves`` the vmap-of-cond rule evaluates both branches of
  every per-level dispatch, so the batched path cannot save the dispatch
  cost. It is performance-only and correct, but measured slower at ``N=1024``.

Sliding topography
------------------

- Sliding patterns advance ``x_shift`` by ``2*beta*dt`` per step. The gap is
  stamped at the **end-of-step** shift and the right-hand side pays the exact
  increment ``delta_s``. If you add a shift-dependent shape, thread
  ``delta_s`` the same way or the discrete mass balance breaks by
  ``delta_s`` per step.
- ``gaussian_defect`` and ``zernike_slider`` are Eulerian: they use raw
  ``X``/``Y`` and ignore ``x_shift``.

Inverse design
--------------

- ``cg_diagnostic`` (used by ``--count_iterations``) has no implicit-diff VJP.
  ``run_inverse_design`` rejects the flag.
- The loss unrolls the full trajectory; compile time and memory, not runtime,
  are the binding constraints at small ``N``/``NT``.

HPC
---

- Submit Slurm jobs from the repository root: the examples source
  ``examples/common.sh`` relative to the submit directory.
- Never load system CUDA modules with the ``cuda12`` extra;
  ``LD_LIBRARY_PATH`` collisions break the bundled wheels.
- Avoid L40s GPUs for FP64 work.
