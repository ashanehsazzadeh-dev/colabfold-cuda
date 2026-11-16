# BioEmu2 in CUDA

A native CUDA/cuBLAS BioEmu2 (microsoft/bioemu2, checkpoint `bioemu2-preview`, MIT), held stage by stage to
af3-any-model's port (`network/bioemu2.py` on its colab branch, itself held to the vendor at 0.000 A) on the same
input. It reads af3-any-model's own blob (`diffuser/~/bioemu2`: the vendor's PyTorch names and `(out, in)`
layouts), and its input comes from the native featuriser (`cpp/featurise`, `bioemu2-featurise`; LocalFold's page featuriser,
`shared/bioemu2/featurise.js`, byte for byte). Steering runs here too: `--sampler=edm_gd|edm_fk|edm_fkc`.

It runs:
- the input embedder: per-atom features and the windowed atom pair, three sliding-window conditioned layers
  (32 queries, 128 centred keys), the mean over each token's atoms -> `s_inputs` (455);
- `z_init` (method conditioning, relative position, token bonds, contact conditioning) and four trunk passes, each
  4 MSA layers (pair-weighted averaging, outer product mean over valid rows, the two Boltz triangle
  multiplications, transitions) then 48 PairMixer blocks (triangle out, triangle in, transition);
- the distogram (Boltz's 64 bins over 2-22 A), whose P(d < 8 A) is the contact map;
- the dual-stream denoiser: 16 layers of a windowed atom transformer and a full 768-wide token transformer, both
  adaLN-Zero on the single conditioning, coupled through every token's centre atom; EDM preconditioning, sigma_data 16;
- Boltz's realigning EDM sampler (gamma 0.8 above sigma 1, noise 1.0, step 1.5 structure / 1.0 equilibrium,
  rho 7, sigma 4e-4..160, 200 steps, a 0 appended), every sample centred on its real atoms.

There is **no confidence head** in this checkpoint: the PDB's B-factors are zero and the confidence files carry
`null` pLDDT, PAE and pTM (and say why) beside the contact probabilities.

The development notes - how it is made fast, the int8 blob's check, what is not done - are in
[`dev/bioemu2.md`](../dev/bioemu2.md).

## Use

```
bash build.sh bioemu2                     # the binary for this GPU
./cf-bioemu2 --out=out.pdb --job=fixtures/bioemu2/6mrr.json
./cf-bioemu2 --out=out.pdb --sequence=GWSTELEKHREEL... --samples=8 --steps=200 --seed=3
```

It featurises in the same process and folds (on the fast path unless `--exact`); the int8 weights (490 MB) are
fetched once into `~/.cache/localfold/af3am-bioemu2` (`cpp/featurise/fetch-weights bioemu2`, pinned in fetch.h), or
under `--weights-dir=<dir>`. `./cf-bioemu2 --help` lists every flag.

| input flag (the native featuriser's) | |
|---|---|
| `--job=<json>` / `--sequence=A:B` | an AlphaFold 3 job (protein, RNA, DNA, CCD and SMILES ligands, modified residues, declared bonds, inline MSAs) |
| `--a3m=<a.a3m>[,<b.a3m>]`, `--paired-a3m=<...>` | an alignment, merged over the protein chains or one a chain, and the paired rows of a complex |
| `--ccd=<components.cif>`, `--ccd-dir=<dir>` | read CCD components from a local dictionary; where components fetched from the RCSB are cached |
| `--mode=equilibrium` | sample the equilibrium ensemble (method token 4, step scale 1.0) instead of a structure (7, 1.5) |
| `--contacts=<json>` | contact conditioning, BioEmu2's `Contact` form (`[{"token1": {"asym_id", "res_id"[, "atom_name"]}, "token2": ..., "max_distance"}]`; a named atom must be a token's centre) |
| `--propagate-from=<pdb\|cif> --lag-ns=1 --propagation-steps=N` | propagation: each sample a trajectory of N lag-time steps from that structure (equilibrium sampling, the frame as `coords_cond`, the endpoint superposed on the previous frame); sample `i * N + k` is trajectory i, step k + 1 |

| binary flag | default | |
|---|---|---|
| `--samples=N` | 5 | samples (all through each denoiser call together) |
| `--steps=N` | 200 | sampler steps (at least 2) |
| `--seed=N` | 0 | this port's own draws (a seeded mt19937 per sample): a different sample from the reference's |
| `--step-scale=S` | the mode's | |
| `--passes=N` | 4 | trunk passes |
| `--exact` | off | float32 throughout - the oracle's arm; the default is the fast path (f16/bf16 tensor cores; `--fast` is still accepted) |
| `--no-fp8` | off | on a card with FP8 tensor instructions (compute capability 8.9 on), the fast path without them |
| `--mem` | off | device memory in use at each phase, and the largest scratch buffers |
| `--sampler=edm\|edm_gd\|edm_fk\|edm_fkc` | edm | the vendor's samplers; the steered three read the input's steering tables, which the featuriser writes when one is chosen (not with a propagation) |
| `--potentials=<yaml>` | the vendor's | steering potentials, as the vendor's flag |
| `--weights-dir=<dir>` | `~/.cache/localfold` | where the weights are kept, and downloaded to when absent |

The binary also folds an already featurised directory, `./cf-bioemu2 <input dir> --weights=<dir>`, where `--weights=`
names a directory holding a `bioemu2*.bin.zst` (the float32 blob for the oracle) and:

| | |
|---|---|
| `--serve=<dir>` | stay resident (common.cuh's serveJobs), each `<id>.job` an input dir and flags |
| `--oracle=<dir>` | `oracle_input.py`'s conversion of a reference dump: every stage's relRMS |

Outputs for `--out=fold.pdb`: `fold.pdb` (sample 0), `fold_sample-<k>.pdb`, `fold_confidences.json` (contact
probabilities, token chain/residue ids, null confidences), `fold_summary_confidences.json`.

## Held to the reference

`python3 bioemu2/gate.py` (and `--only=oracles` / `--only=folds`, `--write` to re-record). The oracle arm runs
every fixture in `fixtures/bioemu2` that has a dump in `oracle-dumps/`, the denoiser fed a REAL sample
re-noised at sigma 160 / 16 / 1 / 0.05 plus a propagation call at a 1 ns lag, from our trunk and from the
reference's own. Worst stage relRMS on the float32 blob:

| target | float32 | `--fast` |
|---|---:|---:|
| 6MRR (71 tokens, single sequence) | 2.1e-6 | 2.2e-3 |
| 6MRR + SEP@3 + GOL | 1.6e-6 | 2.9e-3 |
| RNA + DNA | 3.6e-6 | 3.1e-3 |
| 6MRR + a SMILES glycerol | 2.5e-6 | 2.0e-3 |
| 6MRR equilibrium, two contacts | 2.1e-6 | 3.2e-3 |
| heteromer (156 tokens, 41 paired MSA rows; one pass) | 1.6e-6 | 1.7e-3 |

The int8 blob decodes to af3-any-model's own dequantised values, so the int8 fold's residual - trunk 5e-3 to 7e-3,
distogram 2.7e-2, denoiser 2.4e-2 at sigma 160 - is the quantisation, not this port.

## Timings

The A100 (40 GB SXM4), int8 weights, `--fast`, 5 samples, 200 steps, a process's first fold:

| tokens (atoms) | inputs | trunk (4 passes) | static context | sampler | a step (5 samples) |
|---|---:|---:|---:|---:|---:|
| 71 (599), 6MRR | 43 ms | 226 ms | 47 ms | 3.04 s | 15 ms |
| 255 (2,058), 5CAJ | 40 ms | 569 ms | 49 ms | 6.43 s | 32 ms |
| 494 (3,740), 1TIM A:B | 41 ms | 1,612 ms | 71 ms | 11.54 s | 58 ms |

Fold accuracy, 6MRR from its sequence alone (its crystal, CA RMSD, 5 samples): this port 2.78-3.04 A (mean 2.875,
int8; 2.80-3.04 / 2.88 on the float32 blob), af3-any-model's own `run_alphafold.py --model bioemu2` 2.88-3.20 A
(mean 3.06). Bond geometry against the CCD's ideals on the same targets as colab's own samples: ligand + SEP 0.084
against 0.077 A, RNA + DNA 0.037 against 0.036, mainchain 0.034 and side chains 0.052 on both.
