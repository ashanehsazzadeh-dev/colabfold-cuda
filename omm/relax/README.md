# omm/relax

AlphaFold 2's amber relax - the step that fixes a prediction's clashes and bond geometry before it is published -
natively on the GPU, the same procedure as `alphafold.relax.AmberRelaxation` with `run_alphafold.py`'s settings, with
no Python, OpenMM or PDBFixer at run time.

```
cf-af2 --sequence=... --out=fold.pdb --relax                     # fold, then relax: fold_relaxed.pdb
omm/omm-relax --pdb=fold.pdb --out=fold_relaxed.pdb [--max-outer=3] [--max-iterations=0] [--seed=0]
```

```
C=/usr/local/cuda; $C/bin/nvcc -O3 -std=c++17 -arch=sm_80 -Iomm/relax -o omm/omm-relax omm/relax/relax_main.cu omm/relax/lbfgs/lbfgs.cpp
```

## What it does, step for step as AlphaFold's

| AlphaFold 2 (alphafold/relax) | here |
|---|---|
| `clean_protein`: PDBFixer adds the C-terminal OXT (and moves it in its soft force field), then hydrogens at pH 7 (Modeller: HIS by the H-bond test, CYX in a disulfide; each hydrogen started along its bonds with a random tilt and moved alone in Modeller's force field); one-residue chains removed | `cleanup.h`, the same rules, terms and minimizer settings (the tilt seeded: `--seed`) |
| amber99sb (`createSystem`, NoCutoff, HBonds constraints) | `relax.h` from `amber99sb.inc`, which `gen_amber99sb.py` writes by having OpenMM parameterise every amber99sb protein template; the impropers matched on the real atom order with OpenMM's own rules |
| heavy atoms restrained at 10 kcal/mol/A^2 to the cleaned positions | the same (`relax_gpu.cuh`: every pair on the GPU, no cutoff) |
| `LocalEnergyMinimizer` at 2.39 kcal/mol/A, no iteration limit | `minimize.h`: OpenMM 8.6's CPU-platform minimizer (liblbfgs, OpenMM's bundled copy, MIT; constraints as stiffening springs, then SHAKE) |
| `find_structural_violations` (bonds and angles at 12 sigma, clashes at 1.5 A, within-residue bounds); up to 3 passes, violating residues released from their restraints, hydrogens placed afresh each pass | `violations.h` (tables from `alphafold.common.residue_constants`: `gen_af2_violations.py`), `pipeline.h` |
| the relaxed PDB with hydrogens, each atom's B-factor its residue's CA B-factor in the prediction | the same |

## Against AlphaFold's own

AlphaFold's relax is not deterministic - Modeller's hydrogen tilt is unseeded - so the bar is its own spread. Against
`alphafold.relax` (OpenMM 8.6.1, CPU platform) on cf-af2 predictions:

| | 6MRR | 1BRS (2 chains) | 1TIM | 5CAJ | 816 residues |
|---|---:|---:|---:|---:|---:|
| heavy atoms from AlphaFold's relaxed | 0.057 A | 0.060 | 0.059 | 0.109 | 0.191 |
| two AlphaFold runs from each other | 0.076-0.082 | | | 0.076-0.140 | |
| final energy, kcal/mol (AlphaFold's runs) | -1942 (-1912, -1987, -1996) | -5146 (-5065) | -4478 (-4402) | -5783 (-5590, -6330, -6361) | -21493 (-21437) |
| passes, violations left (AlphaFold's) | 1, 0 (1, 0) | 1, 0 (1, 0) | 1, 0 (1, 0) | 1, 0 (1, 0) | 3, 9 (3, 14) |
| time | 0.3 s | 0.8 s | 1.0 s | 1.0 s | 11 s |
| AlphaFold's time (CPU) | 7 s | 8 s | 9 s | 14 s | 77 s |

The force field is exact: on AlphaFold's own cleaned structures every term count matches `createSystem`'s and the
forces agree to 2e-9 (`test_ff.cpp` against `af2_terms.py`). The violation check gives the same residues as
AlphaFold's on every structure tried, raw predictions with violations included.

Not the same: AlphaFold run with `use_gpu=True` minimizes with OpenMM's GPU minimizer (CommonMinimizeKernel), a
different implementation; this one follows the CPU platform's. A system with an exception further than 128 atoms
apart in order (a disulfide) is handled exactly but outside the mask.

## Files

- `gen_amber99sb.py` -> `amber99sb.inc`; `gen_af2_violations.py` -> `af2_violations.inc` (generated, not edited)
- `relax.h` (structure, force field, host energy), `cleanup.h`, `relax_gpu.cuh`, `minimize.h`, `violations.h`, `pipeline.h`
- `relax_main.cu` (`omm-relax`), `relax_lib.cu` (what cf-af2 links)
- `af2_reference.py` (AlphaFold's relax, the reference), `af2_terms.py` (its cleaned structure and OpenMM's energies),
  `test_ff.cpp`, `test_clean.cpp`, `test_gpu.cu`, `test_relax.cu`
