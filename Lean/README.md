# Lean formalization of the energy-stability proof

Machine-checked (Lean 4 + Mathlib) proof of the **conditional energy stability**
of the normal-impact EHL scheme: the discrete total energy is non-increasing
along any trajectory of the semi-implicit scheme, for any timestep, as long as
the frozen gap stays positive. Companion to the stability appendix of
arXiv:2612.11544.

## Files

| File | Content |
|---|---|
| `EHLStability_fixed.lean` | The complete proof: polarization identity, exact energy balance, dissipation positivity, one-step stability, telescoping, trajectory theorem. |
| `EHLStability_walkthrough.ipynb` | The same proof, chunk by chunk, with mathematical commentary in the paper's notation and an introduction to the Lean constructs used. |
| `lean-toolchain`, `lakefile.toml`, `lake-manifest.json` | Pin the environment: Lean 4.11.0, Mathlib @ `20c73142`, REPL @ `adbbfcb9`. |

## Quick verification (nothing to install)

Open [live.lean-lang.org](https://live.lean-lang.org/?from=lean), paste the full
contents of `EHLStability_fixed.lean`, and run all. The file ends with an axiom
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
lake env lean EHLStability_fixed.lean
```

The notebook needs the `lean4_jupyter` kernel to re-execute ... or simply read
it: its outputs are the verified execution record.
