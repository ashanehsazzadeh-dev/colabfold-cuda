# omm/relax

AlphaFold 2's amber relax - the step that fixes a prediction's clashes and bond geometry before it is published -
natively on the GPU, the same procedure as `alphafold.relax.AmberRelaxation` with `run_alphafold.py`'s settings, with
no Python, OpenMM or PDBFixer at run time.

```
cf-af2 --sequence=... --out=fold.pdb --relax                     # fold, then relax: fold_relaxed.pdb
omm/omm-relax --pdb=fold.pdb --out=fold_relaxed.pdb [--max-outer=3] [--max-iterations=0] [--tolerance=9.99976] [--seed=0]
```

```
C=/usr/local/cuda; $C/bin/nvcc -O3 -std=c++17 -arch=sm_80 -Iomm/relax -o omm/omm-relax omm/relax/relax_main.cu omm/relax/lbfgs/lbfgs.cpp
```

## What it does, step for step as AlphaFold's

| AlphaFold 2 (alphafold/relax) | here |
|---|---|
| `clean_protein`: PDBFixer adds the C-terminal OXT (and moves it in its soft force field), then hydrogens at pH 7 (Modeller: HIS by the H-bond test, CYX in a disulfide; each hydrogen started along its bonds with a random tilt and moved alone in Modeller's force field); one-residue chains removed | `cleanup.h`, the same rules, terms and minimizer settings (the tilt seeded: `--seed`); the hydrogens' force field and their L-BFGS on the GPU |
| amber99sb (`createSystem`, NoCutoff, HBonds constraints) | `relax.h` from `amber99sb.inc`, which `gen_amber99sb.py` writes by having OpenMM parameterise every amber99sb protein template; the impropers matched on the real atom order with OpenMM's own rules |
| heavy atoms restrained at 10 kcal/mol/A^2 to the cleaned positions | the same (`relax_gpu.cuh`: every pair on the GPU, no cutoff) |
| `LocalEnergyMinimizer` at 2.39 kcal/mol (10 kJ/mol/nm), no iteration limit | `minimize.h`: OpenMM 8.6's CPU-platform minimizer (liblbfgs's L-BFGS, run on the GPU by `lbfgs_gpu.cuh`; constraints as stiffening springs, then SHAKE) |
| `find_structural_violations` (bonds and angles at 12 sigma, clashes at 1.5 A, within-residue bounds); up to 3 passes, violating residues released from their restraints, hydrogens placed afresh each pass | `violations.h` (tables from `alphafold.common.residue_constants`: `gen_af2_violations.py`; the clash check on the GPU), `pipeline.h` |
| the relaxed PDB with hydrogens, each atom's B-factor its residue's CA B-factor in the prediction | the same |

## Against AlphaFold's own

The reference is google-deepmind/alphafold's own relax (main, 8815b46; `af2_reference.py --deepmind-relax=<its
alphafold/relax>`), on OpenMM 8.6.1's CPU platform. Its tolerance is 2.39 kcal/mol in every release and 2.39
kcal/mol/nm since its 2025-09-02 unit fix - the same number, 10 kJ/mol/nm; ColabFold's fork of the relax converts it
per A, 10x looser (`omm-relax --tolerance=99.9976` for that). AlphaFold's relax is not deterministic - Modeller's
hydrogen tilt is unseeded - so the bar is its own spread. On cf-af2 predictions:

| | 6MRR | 1BRS (2 chains) | 1TIM | 5CAJ | BPTI (3 disulfides) |
|---|---:|---:|---:|---:|---:|
| heavy atoms from AlphaFold's relaxed | 0.022 A | 0.028 | 0.024 | 0.024 | 0.041 |
| AlphaFold's runs from that one | 0.031-0.045 | | | 0.026-0.076 | |
| final energy, kcal/mol | -2054.9 | -5256.9 | -4619.5 | -6081.3 | -1113.6 |
| AlphaFold's | -2048.3, -2054.3, -2054.9 | -5241.1 | -4629.6 | -6069.6, -6086.3, -6087.6 | -1128.7 |
| passes, violations left (AlphaFold's) | 1, 0 (1, 0) | 1, 0 (1, 0) | 1, 0 (1, 0) | 1, 0 (1, 0) | 1, 0 (1, 0) |
| time, in cf-af2 (its CUDA context up) | 24 ms | 87 ms | 99 ms | 131 ms | 21 ms |
| time, `omm-relax` (CUDA start-up included) | 0.18 s | 0.25 s | 0.26 s | 0.35 s | 0.17 s |
| AlphaFold's time (CPU) | 6.4 s | 10.2 s | 11.5 s | 15.2 s | 6.0 s |

(5CAJ's minimizations spread on both sides. Eight runs each of one prediction: here -6083 kcal/mol at 0.022-0.024 A
from AlphaFold's relaxed (five) or -6048 at 0.061-0.062 (three); AlphaFold's own eight -6059 to -6092, 0.046-0.076 A
from that same relaxed structure.)

At ColabFold's looser tolerance the same holds against its fork (heavy atoms 0.057-0.11 A where its runs differ by
0.08-0.14). An 816-residue prediction that does not relax clean takes all three passes on both sides (violations left:
9 here, 14 AlphaFold's; 11 s against 77 s, measured with the host minimizer and hydrogen placement this one replaced). With the minimizer capped (`--max-iterations=20`) the outer loop runs as
AlphaFold's (2-3 passes, 6-13 residues released) and both land in the same wide spread.

The force field is exact: on AlphaFold's own cleaned structures every term count matches `createSystem`'s and the
forces agree to 2e-9 (4e-10 with disulfides; `test_ff.cpp` against `af2_terms.py`). The violation check gives the same
residues as AlphaFold's on every structure tried, raw predictions with violations included.

Not the same: AlphaFold run with `use_gpu=True` minimizes with OpenMM's GPU minimizer (CommonMinimizeKernel), a
different implementation; this one follows the CPU platform's. A system with an exception further than 128 atoms
apart in order (a disulfide) is handled exactly but outside the mask.

## On the GPU

Everything per evaluation and per iteration is on the device; the host keeps liblbfgs's control flow and a few
scalars.

- **The energy** (`relax_gpu.cuh`): every nonbonded pair once, over tiles of 32 x 32 atoms, a warp a row of up to
  three tiles - positions in float relative to each 32-atom block's first (as exact as a double difference rounded to
  float), the j forces passed lane to lane by shuffle, a row's i forces added once. The bonded terms, the far
  exceptions, the restraints and the constraint springs in one kernel on a second branch of the evaluation's graph,
  beside the pairs. On an A100 the pair kernel is 15 us at 1,170 atoms and 123 us at 7,516 (28 M pairs); the forces
  agree with the host's double to 2e-6 relative.
- **L-BFGS** (`lbfgs_gpu.cuh`): liblbfgs's algorithm - its line search, tests and constants - with every vector on the
  device. A trial (x = xp + step d, the energy, g, g.d) is one graph; an iteration's update (s, y, the norms, the
  two-loop recursion in its compact form: one pass for every dot product it takes, the recursion on scalars, one pass
  for the direction; a cooperative kernel) is another, with the next line search's first trial at step 1 in the same
  graph, taken back if the tests stop the run. The kernels read and write their scalars in pinned host memory.
  Against host liblbfgs on the same energy: the same evaluations and energies to the printed digit, the same
  positions to 1e-4 A (the dot products sum in another order).
- **The hydrogens** (`cleanup.h`): Modeller's force field over every pair with a hydrogen within 1 nm (tiles beyond
  the cutoff skipped by their bounding boxes) and its 50 L-BFGS iterations, on the same two kernels and minimizer.
- **The violation check**: the clash test (every atom pair of every residue pair, in double) a thread a residue pair;
  the same residues as the host's on every structure tried.

Left on the host: PDB text, the bookkeeping that builds the system and places the hydrogens' starts (strings
interned, ~1-14 ms), the OXT's soft minimization (a few atoms), the final SHAKE (under 0.3 ms), the outer loop. An
evaluation inside the minimizer costs 82 us at 1,170 atoms and 206 us at 7,516, everything included; the
stiffening passes of OpenMM's constraint scheme set how many there are (250-1,600 a relax on the targets above).
The run is not bit-reproducible: forces are summed by atomics, and the hydrogens' capped minimization amplifies the
last bits (three runs of one input, one seed: heavy atoms 0.001-0.006 A apart, inside AlphaFold's own spread).

## Files

- `gen_amber99sb.py` -> `amber99sb.inc`; `gen_af2_violations.py` -> `af2_violations.inc` (generated, not edited)
- `relax.h` (structure, force field, host energy), `cleanup.h`, `relax_gpu.cuh`, `lbfgs_gpu.cuh`, `minimize.h`, `violations.h`, `pipeline.h`
- `relax_main.cu` (`omm-relax`), `relax_lib.cu` (what cf-af2 links)
- `af2_reference.py` (AlphaFold's relax, the reference), `af2_terms.py` (its cleaned structure and OpenMM's energies),
  `test_ff.cpp`, `test_clean.cu`, `test_gpu.cu`, `test_relax.cu`
