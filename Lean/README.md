# Lean formalization of the energy-stability proof

Machine-checked (Lean 4 + Mathlib) proof of the **conditional energy stability**
of the normal-impact EHL scheme: the discrete total energy is non-increasing
along any trajectory of the semi-implicit scheme, for any timestep, as long as
the frozen gap stays positive. Companion to the stability appendix of
arXiv:2612.11544.

## Scope and assumptions

This companion covers the **INERTIAL** normal-impact regime with
`beta_sliding = 0`, `thermal_factor = 0`, and time-independent surface
geometry. The gap still evolves through normal rigid-body motion; it is frozen
within each step. The theorem applies to a finite-horizon trajectory satisfying
the scheme's weak-form pressure equation, the Newton update, and the position
update.

The Lean development formalizes an abstract weak formulation, not the JEHLS
implementation or its CG solve. It is conditional: it assumes symmetry and
positive semidefiniteness of the compliance form, positive semidefiniteness of
the frozen Reynolds form (derived from positive face gaps at every step,
including boundary ghost cells), nonnegative `dt` and `M`, and the existence of a
trajectory satisfying the scheme. The closing section of the walkthrough lists
the remaining assumptions. The Lean toolchain pin is a self-contained paper
companion, independent of JEHLS's Python/JAX environment.

## Files

| File | Content |
|---|---|
| `EHLStability.lean` | The complete proof: polarization identity, exact energy balance, dissipation positivity, one-step stability, telescoping, trajectory theorem. |
| `EHLStability_walkthrough.ipynb` | The same proof, chunk by chunk, with mathematical commentary in the paper's notation and an introduction to the Lean constructs used. |
| `lean-toolchain`, `lakefile.toml`, `lake-manifest.json` | Pin the environment: Lean 4.11.0, Mathlib @ `20c73142`, REPL @ `adbbfcb9`. |

## Quick verification (nothing to install)

Open [live.lean-lang.org](https://live.lean-lang.org/?from=lean), paste the full
contents of `EHLStability.lean`, and run all. The file ends with an axiom
audit:

```text
'EHL.energy_balance' depends on axioms: [propext, Classical.choice, Quot.sound]
'EHL.one_step_stability' depends on axioms: [propext, Classical.choice, Quot.sound]
'EHL.cumulative_stability' depends on axioms: [propext, Classical.choice, Quot.sound]
'EHL.trajectory_stability' depends on axioms: [propext, Classical.choice, Quot.sound]
```

The absence of `sorryAx` certifies that no proof step was left unfinished. The
live editor runs a newer toolchain than the pinned one below; the proof uses
only stable Mathlib API and is expected to verify there as well.

## Local reproduction (pinned toolchain)

Requires [elan](https://github.com/leanprover/elan); the pin files select Lean
4.11.0 and Mathlib `20c73142` automatically.

```bash
lake exe cache get            # downloads the pre-built Mathlib cache
lake env lean EHLStability.lean
```

The notebook needs the `lean4_jupyter` kernel to re-execute ... or simply read
it: its outputs are the verified execution record.
