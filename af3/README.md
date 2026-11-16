# AlphaFold 3 in CUDA

`cf-af3` is a native CUDA AlphaFold 3 that also folds the models built on it: Boltz-2, Chai-1, Protenix-2,
IntelliFold-2, RoseTTAFold3, OpenDDE, OpenBind-0 and Mol-1. It takes what AlphaFold 3 takes - an AF3 job JSON in either
dialect, or sequences with alignments - including proteins, DNA, RNA, CCD and SMILES ligands, glycans, ions, modified
residues and bases, covalent bonds, templates, several seeds and samples, and a job's own `userCCD`. With `--search` it
fetches the alignments and templates itself. It writes what AlphaFold 3 writes: the structure (PDB or mmCIF), pLDDT,
PAE, PDE, contact probabilities, pTM/ipTM and their per-chain forms, `has_clash`, `fraction_disordered`, the ranking
score and the ranking CSV, and on request the embeddings and the distogram.

## Quick start

```
bash build.sh af3                          # once: the binary for this GPU (and the featuriser it links)
./cf-af3 --job=fixtures/af3-jobs/kras_g12c_sotorasib.json --out=kras.pdb
./cf-af3 --sequence=GWSTELEKHREEL... --model=boltz2 --search --out=6mrr.pdb
```

One command runs the whole protocol in one process: the model's weights are downloaded the first time, the input is
read and featurised, the MSA search runs if asked, and the fold writes the structure and its confidences. Nothing else
is installed or started - no Python, no Node. Folding the KRAS job above takes 1.6 s from command to PDB on an A100
once the weights are on disk.

`--help` prints every option; with no arguments the binary prints a short usage.

Needs an NVIDIA GPU (T4 and newer: sm_75, sm_80, sm_86, sm_89, ...), the CUDA toolkit to build (`nvcc`, cuBLAS),
`g++`, and `curl` and `gzip` at run time (the weight download and the MMseqs2 search).

## Models

`--model=` picks the checkpoint. All nine run through this one binary on af3-any-model's published int8 weights
(huggingface.co/sokrypton/af3-any-model), each with its own conventions.

| `--model=` | | download |
|---|---|---:|
| `af3` (default) | AlphaFold 3 - Google DeepMind's parameters, **academic non-commercial use only**: the first download asks you to accept the [terms](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md), or pass `--accept-model-terms=alphafold3` | 350 MB |
| `boltz2` | Boltz-2 | 487 MB |
| `chai1` | Chai-1 - also downloads ESM2 3B (2.5 GB), whose embeddings it reads | 312 MB |
| `protenix2` | Protenix-2 | 292 MB |
| `intellifold2` | IntelliFold-2 | 800 MB |
| `rosettafold3` | RoseTTAFold3 (diffusion sampler only) | 352 MB |
| `opendde` | OpenDDE | 541 MB |
| `openbind0` | OpenBind-0 | 351 MB |
| `mol1` | Mol-1 (Molence Bio) - Protenix-2's model at c_z 448 with a PairMixer stack and a 320-wide trunk | 503 MB |

Every set of weights carries its authors' licence; check it before use beyond research.

## Input

**An AlphaFold 3 job file** - `--job=<job.json>`, either dialect (AlphaFold Server's or the open one). It is the
fullest form: proteins, DNA, RNA, ligands by CCD code or SMILES, ions, glycans (a ligand chain of several
components), modified residues and bases, declared covalent bonds (`bondedAtomPairs`), alignments
(`unpairedMsa`/`pairedMsa`) and templates carried inline, `userCCD`, and `modelSeeds` (every seed is folded). All
fourteen of AlphaFold 3's own example jobs fold (`fixtures/af3-jobs/`). A job that asks for a template search wants
`--search-templates`.

**Pocket and contact constraints** - af3-any-model's `constraints`, read by the two models trained on them, Boltz-2
and chai-1; every other model refuses a job that carries one:

```json
"constraints": [
  {"pocket": {"binder": "B", "contacts": [["A", 9], ["A", 12], ["A", 16]], "maxDistance": 6.0}},
  {"contact": {"token1": ["A", 41], "token2": ["B", 1, "PG"], "maxDistance": 8.0}}
]
```

A pocket asks the binder chain to sit within `maxDistance` of each listed residue; a contact asks two tokens to (a
residue, or a ligand's atom - Boltz-2 only). `force` (Boltz's sampler steering) is refused. A job without constraints
folds exactly as it would otherwise.

**Crosslinks** - [af3x](https://github.com/KosinskiLab/af3x)'s `crosslinks`: each pair becomes the crosslinker
itself, a ligand covalently bonded to the two residues it joins, rather than a distance:

```json
"crosslinks": [{"name": "DSSO", "residue_pairs": [[["A", 27], ["B", 21]]]}, {"name": "sulfo-SDA", "residue_pairs": [[["A", 49], ["B", 35]]]}]
```

An NHS-ester end bonds LYS NZ, SER OG, THR OG1, TYR OH or residue 1's N; a diazirine end (the SDA family, a pair's
second residue) the residue's last side-chain atom. The crosslinkers are built in, so a job needs no `userCCD`. A
residue carries one crosslink: a pair on a residue already crosslinked is dropped, with a note, as af3x does. Any model
takes them. A crosslink is a declared bond, not a hard constraint: crosslinks the model cannot satisfy together get
broken, and how hard a model holds a declared bond is the model's own.

**Or flags**, for the common cases:

| flag | |
|---|---|
| `--sequence=<A>:<B>:...` | the chains, joined by `:` (a comma inside a sequence is one chain with an unknown residue) |
| `--kinds=protein,dna,rna` | each chain's kind, in order (protein when absent) |
| `--ligands=GOL,ATP` | ligands by CCD code, one copy each |
| `--smiles='CCO\|c1ccccc1'` | ligands by SMILES, `\|`-separated: the conformer is built natively |
| `--modify=SEP@3[@<chain>]` | modified residues or bases, `CODE@position` (1-based), comma-separated |

### The alignment

None (single sequence) by default.

- `--search` - the protein chains' alignments from the ColabFold MMseqs2 server, the paired block included for a
  complex. **It sends your sequences to api.colabfold.com**, which is why it is a flag. The alignment is kept beside
  the structure as `<out>.a3m`, so a second fold can reuse it with `--a3m=`.
- `--msa-server=<url>` - another MMseqs2 server (your own) for `--search` and `--search-templates`, in place of
  https://api.colabfold.com.
- `--a3m=<a.a3m>[,<b.a3m>]` - one per protein chain; `--paired-a3m=` for a complex's paired rows.
- `--max-msa=1024` - the rows a trunk pass reads, drawn afresh each pass from the whole alignment; at most 1024
  (AlphaFold 3's `num_msa`, which every model of its lineage keeps), and a larger value is refused rather than capped.

### Templates

Up to four slots.

- `--template=<file>:<chain>[@<query chain>]` - a PDB or mmCIF chain aligned to a query chain (0-based, 0 when
  absent). `,` separates slots. `+` joins parts into one slot spanning several chains - one structure placing them,
  its interface included: `--template=1brs.pdb:A@0+1brs.pdb:D@1`. `&` packs each chain's own template into one slot
  as AlphaFold 3 does, the chains masked from each other: `--template=a.pdb:A@0&b.pdb:A@1`.
- `--no-span-chains` - a `+`-joined slot's chains masked from each other, as `&` packs them.
- `--search-templates` - each protein chain's best four hits from the same MMseqs2 search, fetched and aligned, every
  chain's k-th in slot k as AlphaFold 3 does. It sends the sequences to the server as `--search` does.
- `--template-search-chains=0,1` - with `--search`: each listed chain's best hit, every chain's in one slot.

## Fold options

| flag | default | |
|---|---|---|
| `--out=<path>` | `fold.pdb` | `.cif` writes mmCIF |
| `--samples=N` | 1 | diffusion samples a seed, ranked by AlphaFold 3's ranking score |
| `--seed=N`, `--seeds=a,b,c` | the job's `modelSeeds`, else 42 | every seed is folded; one trunk serves them all |
| `--recycles=N` | 3 | trunk recycles (N+1 passes) |
| `--recycle-tolerance=<A>` | off | stop recycling once two consecutive passes move the predicted distances by less than this RMS |
| `--steps=N` | 200 | diffusion steps |
| `--update=`, `--schedule=`, `--no-churn` | `exponential`, `geometric` | the diffusion step and noise schedule; `--update=euler --schedule=karras` is AlphaFold 3's own walk; `--no-churn` drops the noise injection. `--update=multistep` (with `--multistep-below=<A>`) is an experiment. `chai1` takes them on its own sampler: its default is the exponential step on its own schedule (`--update=euler` its older step, `--schedule=geometric` the lineage's schedule) |
| `--step-scale=<S>` | the model's own (AF3 1.5, chai-1 2) | the update's scale, the exponent of the exponential step - an experiment's knob |
| `--chai-second-order` | | chai-1's two denoiser calls a step (chai-lab's own sampler) |
| `--af3-defaults` | | AlphaFold 3's own run settings where the command sets neither: 10 recycles, 5 samples |
| `--motif=<file>`, `--motif-until=<A>` | | motif inpainting: each diffusion step's denoised estimate has the listed atoms put at their target coordinates, the target first fitted rigidly onto the estimate's own atoms (so the motif keeps its shape and the fold chooses where it sits). Lines `<token> <atom> <x> <y> <z>`, a token 0-based or `-<asym id>` for a whole chain (a ligand's atoms by name), three at least. `--motif-until` stops it below that noise level, so the last steps are the model's own |
| `--frames=<dir>` | | every intermediate result as it lands (below) |
| `--save-embeddings`, `--save-distogram` | | what AlphaFold 3's flags of the same names write (below) |

### Precision

The default is the fast path: f16/bf16 storage on the tensor cores, accumulation in float32 (`--fast` is accepted and
changes nothing).

- `--exact` - float32 throughout, the path held to the reference to about 1e-6; slower.
- `--no-fp8` - on a card with FP8 tensor instructions (compute capability 8.9 on: an L4, an RTX, a Blackwell), the fast
  path without its FP8 GEMMs and attention. FP8 is an approximation; without it the fold is the one an A100 makes. A
  card without FP8 takes the flag and changes nothing.

### GPUs and memory

- `--gpus=N|all` - one fold across several GPUs, one process a GPU with the pair split between them; one job at a time.
  Not with `--serve`, `--frames`, `--save-*` or `--recycle-tolerance`, nor `chai1` or `opendde`.
- `--memory=<GB>` - hold the fold to this much device memory; the big-input paths take over sooner.

### Diagnostics

- `--mem` - the device memory in use at each phase, and the largest scratch buffers.
- `--stages` - each stage's time, the trunk's and the diffusion's.
- `--profile` - the GPU's busiest kernels (needs CUPTI, the CUDA toolkit's `extras/CUPTI/lib64`).

## Output

For `--out=fold.pdb`:

| file | |
|---|---|
| `fold.pdb` (or `.cif`) | the structure (the best sample when there are several), B-factors are pLDDT |
| `fold_confidences.json` | `atom_chain_ids` and `atom_plddts` in the structure's atom order, the PAE matrix (`pae`), `contact_probs`, `token_chain_ids`, `token_res_ids` - AlphaFold 3's layout |
| `fold_summary_confidences.json` | `ptm`, `iptm`, `chain_ptm`, `chain_iptm`, `chain_pair_iptm`, `chain_pair_pae_min`, `chain_pair_max_contact`, `chain_plddt`, `mean_plddt`, `has_clash`, `fraction_disordered`, `ranking_score` |
| `fold_sample<k>.pdb` + its two JSONs | each sample (`fold_seed<s>_sample<k>.pdb` with several seeds) |
| `fold_ranking_scores.csv` | seed, sample, ranking score |
| `fold.a3m` | the searched alignment (`--search`) |
| `fold_single_embeddings.npy`, `fold_pair_embeddings.npy` | `--save-embeddings`: the trunk's last pass, tokens x 384 and tokens x tokens x 128 |
| `fold_distogram.npy` | `--save-distogram`: tokens x tokens x bins, the head's probabilities |

The mmCIF is written as AlphaFold 3 writes it (entities, polymer sequences and chains declared, pLDDT in
`B_iso_or_equiv`), so AlphaFold 3's own reader and gemmi both load it.

Samples are ranked by AlphaFold 3's ranking score, `0.8 ipTM + 0.2 pTM + 0.5 fraction_disordered - 100 has_clash`
(pTM alone for one chain). The two structure terms are AlphaFold 3's own definitions: `has_clash` is a polymer chain with more
than 100 atoms, or half its atoms, within 1.1 A of a non-neighbouring polymer atom; `fraction_disordered` is the share
of protein residues whose DSSP accessibility, averaged over 25 residues, exceeds 0.581 of their maximum. Both are exact
against AlphaFold 3's functions. Sample k of seed s draws exactly what a one-sample run seeded s + k 2^32 draws, so it
can be reproduced alone.

### Watching a fold

`--frames=<dir>` writes each intermediate result while the fold runs: `contacts-PP-of-NN.u8` after every trunk pass
(an n x n byte map of contact probability x 255) and `frame-SSSS.pdb` for every diffusion step's prediction. Files
land complete (written then renamed), so a viewer can poll the directory.

## Weights

Downloaded once into `af3am-<model>/` in `~/.cache/localfold`, or in the directory `--weights-dir=<dir>` names. The
download is locked, so two folds asking at once share one, and an interrupted one leaves nothing that reads as
finished. `cpp/featurise/fetch-weights <model>` fetches without folding (it takes `--weights-dir` too).

## Ligand and residue definitions (the CCD)

A ligand, ion or modified residue named by its CCD code is read from wwPDB's chemical component dictionary. By default
each component is fetched from the RCSB the first time it is used and cached in `~/.cache/localfold/ccd`
(`--ccd-dir=<dir>` names another), so a new component needs the network once. To fold with none:

- `cpp/featurise/fetch-weights ccd` downloads the whole dictionary once into the
  weights directory as `ccd/components.cif` (519 MB uncompressed, ~6 s), and every fold then reads it - no `--ccd`
  needed;
- or `--ccd=<components.cif>` names a dictionary you already have (AlphaFold 3 installs carry one; `.gz` works, plain
  is ~30x faster to read).

A run that reads a dictionary reads that alone: a code it lacks is refused (`Error: XYZ is not in the CCD ...`), never
fetched from the network behind it. Folds are byte-identical either way.

## Many folds

- `--batch=<file>` folds every line of `<file>` (`<out.pdb> <input flags>`, quoted as a shell would; the command's
  own input and fold flags apply to every line) in one process: the weights load once, every fold after the first is
  warm, and each line is featurised while the ones before it fold - three folds in 2.4 s where three commands take
  4.4. Each input's outputs are byte-identical to folding it alone.
- `--serve=<dir> [--model=<model>]` stays up with that model's weights on the device and every kernel warm (stop it
  with Ctrl-C or a signal). Each `./cf-af3 --server=<dir> --job=... --out=...` then featurises its input for the
  server's model, hands it over, waits, prints the server's output and exits with its status - 6MRR in 0.46-0.52 s a
  command, against ~1.5 s starting both each time. A served job takes its own `--samples`, `--steps`, `--recycles`,
  `--seed(s)`, sampler flags, `--af3-defaults`, `--recycle-tolerance`, `--save-*`, `--chai-second-order`,
  `--motif` and `--frames`; any other flag, a precision that is not the server's, another model, or a server that is
  not running is refused by name. The outputs are byte-identical either way.

## Limits and errors

- How large a fold fits depends on the card's memory: about 8,300 tokens on a 40 GB A100, about 3,200 on a 16 GB T4,
  and about 10,900 on an 80 GB card by the same rule; 10,127 tokens folded on a 96 GB RTX PRO 6000 in 7.4 minutes at
  one pass and 100 steps. The memory-saving paths for large inputs take over automatically when the card is short of
  room. A fold that would not fit is refused before anything is allocated, with the longest this card takes. The
  figures are AlphaFold 3's; OpenDDE and IntelliFold-2, whose pairs are 3-4x wider, take fewer tokens.
- For large folds, use 100 diffusion steps: at 25 the sampler is not converged past ~2,000 tokens.
- A refusal is one line, `Error: ...`, and a nonzero exit: an unknown model or flag, a job the reader cannot take, a
  flag the input cannot use.

## Accuracy

Each model is held stage by stage to af3-any-model's own reference (its oracle dumps), and folded against deposited
structures. AlphaFold 3 on the float32 path (`--exact`) against its reference on 6MRR:

| seam | `--exact` | fast path |
|---|---|---|
| z_after_msa | 1.0e-4 | 1.2e-4 |
| trunk_out_pair | 3.0e-5 | 4.2e-4 |
| one denoiser call | 1.8e-5 | 1.8e-3 |
| confidence PAE / PDE | 2.8e-6 / 3.7e-6 | |

The other models, against their own af3-any-model references, and 6MRR folded from its sequence on the published int8
weights (CA RMSD to the crystal, one sample):

| model | trunk pair against its reference | 6MRR |
|---|---|---:|
| AlphaFold 3 | 3.0e-5 | 0.620 A |
| Boltz-2 | 4.5e-7 | 0.573 A |
| Protenix-2 | 1.0e-6 | 1.536 A |
| IntelliFold-2 | 4.5e-2 (on its int5 bundle: the quantisation) | 1.564 A |
| RoseTTAFold3 | 4.85e-2 (on its int5 bundle) | 1.644 A |
| OpenBind-0 | 5.4e-7 | 1.716 A |
| OpenDDE | 9.6e-7 | 1.519 A |
| Chai-1 | 2e-7 to 6e-7 | 0.92-1.93 A over five samples |
| Mol-1 | 5.7e-8 to 1.3e-6 | 1.45-1.53 A over five seeds |

With their crystals as templates, 5CAJ folds to 0.139 A and barnase-barstar to 0.493 A (AlphaFold 3, single
sequence); 5CAJ with its alignment folds to 1.93 A, pLDDT 95.1.

## Speed

Against each model's own code on an A100-SXM4-40GB: warm (weights resident), single sequence, 4 trunk passes (3
recycles), 200 diffusion steps, one sample. Seconds, `cf-af3` / the reference, and the speed-up. Each reference is timed
over its own forward pass, with featurisation (and Chai-1's ESM2 embedding) outside the timing on both sides. AlphaFold 3
and Chai-1 pad their input up to a size bucket, so their cells are only at lengths that are already a bucket.

| model | 68 | 256 | 384 | 512 |
|---|---|---|---|---|
| AlphaFold 3 | | 0.68 / 3.04 · 4.5x | 1.10 / 4.61 · 4.2x | 1.67 / 6.85 · 4.1x |
| Boltz-2 (with cuEquivariance) | 0.38 / 9.16 · 24x | 0.81 / 9.57 · 12x | 1.31 / 10.71 · 8.2x | 2.08 / 14.97 · 7.2x |
| Protenix-v2 | 0.40 / 9.92 · 25x | 1.10 / 10.49 · 9.6x | 1.99 / 12.14 · 6.1x | 3.26 / 15.52 · 4.8x |
| IntelliFold-2 | 0.47 / 42.9 · 91x | 2.19 / 50.1 · 23x | 4.55 / 109.2 · 24x | 8.00 / 113.1 · 14x |
| RoseTTAFold3 | 0.35 / 14.07 · 41x | 0.70 / 16.85 · 24x | 1.15 / 22.59 · 20x | 1.75 / 31.15 · 18x |
| Chai-1 | | 0.74 / 17.41 · 23x | 1.37 / 30.94 · 23x | 2.27 / 50.42 · 22x |
| OpenDDE | 0.53 / 9.24 · 17x | 1.97 / 11.56 · 5.9x | 3.88 / 16.88 · 4.4x | 6.64 / 27.40 · 4.1x |
| Mol-1 | 0.45 / 8.51 · 19x | 1.79 / 10.46 · 5.8x | 3.57 / 13.35 · 3.7x | 6.11 / 19.31 · 3.2x |
| OpenBind-0 | 0.36 / 13.22 · 37x | 0.72 / 12.80 · 18x | 1.15 / 14.24 · 12x | 1.74 / 18.79 · 11x |

With an alignment (5CAJ, 261 residues, 7,907 rows): Boltz-2 0.92 / 10.60 (12x), Protenix-v2 1.40 / 10.98 (7.8x),
IntelliFold-2 2.46 / 105.9 (43x), RoseTTAFold3 0.82 / 17.40 (21x), OpenDDE 2.10 / 12.12 (5.8x), Mol-1 2.39 / 10.81
(4.5x), OpenBind-0 0.81 / 12.82 (16x); AlphaFold 3 and Chai-1 pad 261 to 384.

The references: AlphaFold 3 through af3-any-model's JAX with DeepMind's weights, Boltz 2.2.1, Protenix-v2, IntelliFold-2
(v2), RoseTTAFold3 (foundry), Chai-1 0.6.1 with ESM2 3B, OpenDDE 1.1.0, Mol-1, and OpenBind-0 through OpenFold3 0.5.0
with its `of3-ob` checkpoint, each in bf16 where it offers it. A first fold in a fresh process is within about 10% of a
warm one; JAX AlphaFold 3's first call adds a minute or more of compilation, and OpenFold3's first adds 4-10 s of Triton
compilation.

## The gate

`python3 af3/gate.py` folds 6MRR from its sequence through every model but chai-1, plus AlphaFold 3 on ligands, a
modified residue, DNA, a glycan, AlphaFold 3's kitchen-sink job, 5CAJ with its alignment, and 5CAJ and barnase-barstar
with their crystals as templates; it scores each against the deposited structure and holds its RMSD, mean pLDDT and pTM to
`af3/gate-baseline.json`; its `served` arm folds every case again on one resident server and holds each to its cold
fold. Run it after any change to the kernels. `--write` re-records the baseline, `--only=` takes models or case names. A baseline is one machine's: a fold does
not reproduce to the digit on another GPU. `python3 af3/score.py <pred.pdb> <ref.pdb> [A,D]` scores a fold (a complex
with one superposition over all chains), and `python3 af3/bonds.py <fold.pdb>` its bond lengths by class.

---

How the port was built, measured and checked - the kernels, what was tried and not taken, the memory studies and the
multi-GPU work - is in [dev/af3.md](../dev/af3.md).
