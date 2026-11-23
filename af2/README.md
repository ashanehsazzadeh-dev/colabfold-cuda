# AlphaFold 2 in CUDA

A native CUDA/cuBLAS AlphaFold 2: the five monomer models and the five AlphaFold-Multimer v3 models, in one binary,
`cf-af2`. It takes a sequence (or an AlphaFold 3 job file), an optional alignment and template, and writes the
structure with its confidences (pLDDT, PAE, pTM, ipTM). The input is featurised in the same process, so nothing else
is installed or started - no Python, no Node.

It is held stage by stage to a JAX AlphaFold 2 reference on exactly the same input, and its features are byte for byte
the ones the LocalFold website builds.

## Quick start

```
bash build.sh af2                          # once: the binary for this GPU (and the featuriser it links)
./cf-af2 --sequence=GWSTELEKHREEL... --search --out=6mrr.pdb
./cf-af2 --sequence=<barnase>:<barstar> --model=model_1_multimer_v3 --search --out=1brs.pdb
```

One command runs the whole protocol: the model's weights are downloaded the first time, the input is featurised, the
MMseqs2 search runs if asked, and the fold writes the structure and its confidences.

Needs an NVIDIA GPU (T4 and newer), the CUDA toolkit to build (`nvcc`, cuBLAS), `g++`, and `curl` and `gzip` at run
time. `--help` prints every option; with no arguments the binary prints a short usage.

More examples:

```
./cf-af2 --out=ub.pdb --job=fixtures/af3-jobs/ubiquitin_monomer.json --model=model_3_ptm   # any of the ten
./cf-af2 --out=5caj.pdb --sequence=<SEQ> --a3m=fixtures/5caj-a.a3m
./cf-af2 --out=5caj.pdb --sequence=<SEQ> --template=fixtures/5caj-crystal.pdb:A
./cf-af2 --out=1brs.pdb --sequence=<A>:<D> --model=model_1_multimer_v3 \
    --template=fixtures/1brs-crystal.pdb:A+D
```

## Models

| `--model=` | | download |
|---|---|---:|
| `model_1_ptm` (default), `model_2_ptm` | AlphaFold 2 monomer (pTM heads), with a template embedder | 74 MB, + 43 MB for model 2 |
| `model_3_ptm`, `model_4_ptm`, `model_5_ptm` | the monomer's template-free models | 74 + 43 MB |
| `model_1_multimer_v3` ... `model_5_multimer_v3` | AlphaFold-Multimer v3, all five with templates | 74 MB, + 43 MB for 2-5 |

These are the LocalFold website's own bundles: model 1 of each as int5, models 2-5 as 3-bit differences on it.
AlphaFold 2's parameters are Google DeepMind's, released under CC BY 4.0.

A complex can go through either family: the multimer models were trained on complexes; a monomer model folds the
chains joined with a residue-index gap, its alignment block-diagonal.

## Input

**Protein chains only.** AlphaFold 2 has no ligands, nucleic acids, modified residues or declared bonds - a job
carrying any of them is refused by name rather than folded without it, and so are the flags (`--ligands`,
`--smiles`, `--modify`, `--kinds`). For those, use af3 or ef2.

- `--job=<job.json>` - an AlphaFold 3 job file whose sequences are all proteins (its copies become chains);
- or `--sequence=<A>:<B>:...` - chains joined by `:`.

**The alignment**: none (single sequence) by default.
- `--search` - from the ColabFold MMseqs2 server: each distinct chain searched, the paired block added for a
  complex, merged the way the chosen weights read it (dense within an entity and block-diagonal between entities
  for the multimer, block-diagonal throughout for a monomer). **It sends your sequences to api.colabfold.com.** The
  alignment is kept as `<out>.a3m`. `--msa-server=<url>` sends them to another MMseqs2 server instead (your own).
- `--a3m=<a.a3m>[,<b.a3m>]` - one per chain (one file for a single chain); `--paired-a3m=` for a complex's paired rows.
- `--max-msa=512`, `--max-extra=1024` - cluster centres and extra rows; `--seed=N` (0) seeds which rows are sampled.

**Templates** - one template slot, as AlphaFold 2 takes it:
- `--template=<file>:<chain>[@<query chain>][+<file>:<chain>@<query chain>...]` - a PDB or mmCIF chain aligned to
  a query chain (0-based), `+` adding another chain's part to the same slot: `--template=1brs.pdb:A@0+1brs.pdb:D@1`
  (or `1brs.pdb:A+D`: A onto chain 0, D onto chain 1). A monomer model takes a template on its one chain; models
  3-5 of the monomer have no template embedder and refuse one.
- `--template-search-chains=0,1` (with `--search`) - the search's best hit for each listed chain.

## Fold options

| flag | default | |
|---|---|---|
| `--out=<path>` | `fold.pdb` | |
| `--recycles=N` | 3 | N+1 passes through the network |
| `--tolerance=<A>` | off | stop early once a pass moves the structure less than this (ColabFold's rule, from the second pass on) |
| `--frames=<dir>` | | every pass's result as it lands (below) |
| `--relax` | | AlphaFold 2's amber relax on the fold, as `run_alphafold.py` runs it, natively on the GPU ([`omm/relax`](../omm/relax/README.md)): `<stem>_relaxed.pdb` beside the fold |
| `--exact` | | float32 throughout - the path held to the reference at ~1e-6; slower. The default is the fast path: f16/bf16 storage on the tensor cores |
| `--no-fp8` | | no FP8 form on a card that has them (compute capability 8.9 on: an L4, an RTX, a Blackwell): FP8 is an approximation, and without it the fold is the one an A100 makes. A card without FP8 takes it and changes nothing |
| `--mem` | | the device memory in use at each phase, and the largest scratch buffers |
| `--profile` | | the GPU's busiest kernels (needs CUPTI, the CUDA toolkit's `extras/CUPTI/lib64`) |
| `--weights-dir=<dir>` | `~/.cache/localfold` | where the weights are kept, and downloaded to when absent |

## Output

For `--out=fold.pdb`:

| file | |
|---|---|
| `fold.pdb` | the structure, B-factors are pLDDT, one chain per input chain |
| `fold_confidences.json` | per-atom pLDDT, the PAE matrix, contact probabilities, token chain/residue ids - AlphaFold 3's layout, so the same viewers read it |
| `fold_summary_confidences.json` | pTM, ipTM (complexes), mean pLDDT |
| `fold.a3m` | the searched alignment (`--search`) |
| `fold_relaxed.pdb` | (`--relax`) the relaxed structure, hydrogens included, B-factors the residue's pLDDT |

## What it prints

A line for every pass as it finishes - the recycles, so a run can be watched converging:

```
AF2 multimer: 199 residues, 1 MSA rows, 1 extra, 4 passes (loaded in 0.3 s)
  pass 1/4: mean pLDDT 37.38  pTM 0.2177  ipTM 0.0871
  pass 2/4: mean pLDDT 38.13  pTM 0.2012  ipTM 0.0789  moved 4.09 A
  pass 3/4: mean pLDDT 39.90  pTM 0.2126  ipTM 0.0839  moved 4.77 A
  pass 4/4: mean pLDDT 42.20  pTM 0.2591  ipTM 0.0906  moved 1.45 A
mean pLDDT 42.20  pTM 0.2591  ipTM 0.0906  -> bb.pdb  (4 passes, 495.9 ms)
```

`moved` is how far the structure changed since the previous pass - the RMS change of every CA-CA distance, the
same measure `--tolerance` stops on.

## Watching a fold

`--frames=<dir>` writes every pass while it runs: `pass-PP-of-NN.pdb` (the structure), `pass-PP-of-NN.json` (its
pLDDT and pTM/ipTM), `pae-PP-of-NN.u8` and `contacts-PP-of-NN.u8` (n x n byte maps). Files land complete, so a
viewer can poll the directory.

## Weights

Downloaded once into `model/`, `model-multimer/` and `model-{mono,multi}-<N>-delta/` in `~/.cache/localfold`, or in
the directory `--weights-dir=<dir>` names. `cpp/featurise/fetch-weights model_3_ptm ...` fetches without folding (it
takes `--weights-dir` too).

## Limits and errors

- Large inputs switch to memory-saving paths on their own when the whole form would not fit; the answer is the same.
  From a single sequence, AlphaFold 2 folds up to about 4,000 residues on a T4 (15 GB; 4,500 does not) and 7,000 on a
  40 GB A100. Past its limit a fold ends in "out of device memory" rather than being refused up front.
- A refusal is one sentence, `Error: ...`, and a nonzero exit.

## Accuracy

With `--exact`, the atoms agree with the float32 JAX reference to 2e-5 or better (most cases ~1e-6); on the default
fast path they are within 4e-4 to 5.5e-3, pLDDT within 0.01. Against deposited structures (the gate's cases):

| case | CA RMSD | pLDDT |
|---|---:|---:|
| 6MRR from its sequence | 1.882 A | 85.17 |
| 5CAJ with its 7907-row alignment | 1.827 A | 96.07 |
| 5CAJ with its crystal as a template | 0.205 A | 97.39 |
| 1BRS A:D with its crystal as a template | 0.287 A | 94.94 |

The website's int5 weights cost little against DeepMind's float32 ones: 6MRR 1.900 A / pLDDT 84.58 against 1.882 /
85.17, 5CAJ with its own crystal 0.217 A / 97.22 against 0.205 / 97.4. This port and ColabFold fold 6MRR and 5CAJ to
within 0.02 A of each other against the crystal.

## Speed

Against ColabFold 1.6.3 on an A100-SXM4-40GB: warm, `model_1_ptm`, 4 passes (3 recycles, early stop off), the same
inputs and settings on both sides. Seconds, `cf-af2` / ColabFold, and the speed-up:

| | 68 residues | 261 | 522 | 1,044 | 261 + 7,907-row alignment |
|---|---:|---:|---:|---:|---:|
| ColabFold with its fast kernels (colabfold-kernels 0.9.0) | 0.06 / 0.10 · 1.75x | 0.29 / 0.37 · 1.28x | 1.06 / 1.30 · 1.23x | 5.19 / 6.11 · 1.18x | 1.07 / 1.42 · 1.33x |
| ColabFold, plain JAX | 0.06 / 0.60 · 10x | 0.29 / 3.42 · 12x | 1.06 / 10.1 · 10x | 5.19 / 40.1 · 7.7x | 1.07 / 8.93 · 8.3x |

## On Colab and the website

LocalFold's Colab backend folds with this binary: its worker (`python/localfold/worker.py` in the LocalFold
repository) keeps the model resident (`cf-af2 - --serve=<dir>`) and streams every pass to the page.

## Gate

`python3 af2/gate.py` folds six cases (6MRR from its sequence; 5CAJ from its sequence, with its alignment and with its
crystal as a template; 1BRS A:D from its sequences and with its crystal), scores them against the deposited structures and holds them to `gate-baseline.json`; it also
checks every local reference dump it finds against its bounds. `python3 af2/gate.py --write` re-records the baseline
after a deliberate change. The baseline is the machine's own.

---

Development notes - what was measured, tried, taken and not taken, the kernels, memory, exactness tables and the
traps: [dev/af2.md](../dev/af2.md).
