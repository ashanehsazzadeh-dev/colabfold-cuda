# RFD4-Proteina on CUDA

`./cf-rfd4p` runs RFD4-Proteina, a generative design model: from a job that describes what to build - a length, a
contig of segments, an input structure to keep parts of, and conditions on them - it samples a new all-atom protein
(backbone, sequence and side chains) by flow matching, and writes it as PDB or mmCIF. A job file goes in and a
structure comes out, in one process: the featuriser, the trunk, the autoencoder's two halves and the flow sampler
are all here, with no Python, JavaScript or PyTorch on the path.

It runs every task RFD4-Proteina's shipped presets cover: unconditional design, fold-conditioned design (CATH and
secondary structure), motif scaffolding (indexed and unindexed), protein-protein interface (binder) design, DNA
binding, small-molecule binding, partial diffusion and inverse folding.

The development notes - how each stage is held to its reference, the speed work, what was measured and not taken -
are in [`dev/rfd4p.md`](../dev/rfd4p.md).

## Quick start

```
bash build.sh rfd4p                                    # ./cf-rfd4p (not built by a plain `bash build.sh`)
./cf-rfd4p --job=cpp/rfd4p/featurise/gate-fold.json --out=design.pdb
generated 53 residues, 458 atoms over 60 steps (120 trunk passes) -> design.pdb
  sampling 0.68 s
```

The first run downloads LocalFold's published int8 bundle of the weights (331 MB of core shards and the 138 MB
encoder that partial diffusion and inverse folding read) into `~/.cache/localfold` (or `--weights-dir=<dir>`).

Example jobs, each a working file, are in `cpp/rfd4p/featurise/` (`gate-*.json`, and `gate-examples.yaml` in
upstream's YAML shape). The structures the presets design against are in `fixtures/examples/`, and raw PDB entries
in `fixtures/rcsb/`. An input path in a job is relative to the job file.

| task | example job | what it does |
|---|---|---|
| unconditional | `gate-fold.json`, `gate-pair.json` (two chains), `gate-oracle-uncond.json` | contig segments only, no input |
| fold-conditioned | `gate-metrics.json`, `gate-conditions-interactions.json` | secondary structure (`C_SEC`) and CATH (`C_CATH`) conditions |
| motif scaffolding, indexed | `gate-oracle-motif.json` (`motif_idx_1prw`) | a motif kept at fixed positions in a new scaffold |
| motif scaffolding, unindexed | `gate-unindexed.json` (`motif_unidx_1prw`) | the motif placed wherever the model puts it |
| internal coordinate groups | `gate-oracle-groups.json`, `gate-crdgroups.json` | motifs that keep their shape but not their frame (`C_CRDGRP`) |
| protein-protein interface | `gate-oracle-ppi.json` (`ppi_pdl1`), `gate-oracle-binder.json`, `gate-examples.yaml` (`--example=binder`) | a binder against a target chain, with hotspots (`C_HOT`) |
| DNA binding | `gate-oracle-dna.json` (`dna_7m5w`), `gate-raw-bcif.json` | a protein against a DNA duplex |
| small-molecule binding | `gate-oracle-sm.json` (`sm_sam`), `gate-oracle-disco.json` | a binder around a ligand, chirality kept |
| a raw PDB entry as input | `gate-raw-6mrr.json`, `gate-raw-1brs.json`, `gate-structure-contig.json` | a contig and conditions over a deposited structure |
| mixed polymers | `gate-mixed.json` | protein, DNA and RNA segments generated together |
| partial diffusion | `gate-partial-1brs.json`, `gate-partial.json`, `gate-partial-t.json`, `gate-partial-couple.json` | a known structure noised part-way and denoised: a diversified scaffold |
| inverse folding | `gate-inverse.json` | the backbone held, the sequence and side chains redesigned |
| sampler settings | `gate-sampling.json` | upstream's `sampling` block (below) |

The `gate-*` jobs that the gate runs short (3-25 steps) exist to reach one part of the featuriser and are not
converged; set `nsteps` to 60 for a real design.

## The job file

A job is RFD4-Proteina's condition spec, as JSON or YAML. YAML may hold several named examples with `global_args`
folded into each; `--example=<name>` picks one (a file with several and no `--example=` is refused).

| field | |
|---|---|
| `contig` | the chain(s) to build, segments joined by `,`: `name:min-maxP` a new segment of a length drawn from the range (suffix `P` protein, `D` DNA, `R` RNA; the name lets a condition select it), `50-50` an unnamed one, `A16-35` residues 16-35 of the input's chain A kept, `/0` a chain break. Required without an input |
| `input` | an input structure: mmCIF or BinaryCIF, plain, gzip or Zstandard; a path or a list of paths |
| `conditions` | `{condition: {value: [{"select": ...}, ...]}}`: each arm applies its value to the atoms its selections match; arms apply in the order the file writes them, the last winning an atom two select |
| `input_as_annotated_cif` | `true`: the input already carries its conditions as annotations (the presets' `.cif.zst` files) and is the whole job. Otherwise the input is a raw structure, prepared as upstream prepares one (one alternate conformer, waters and hydrogens dropped, missing atoms added, link chemistry applied, assembly 1 of a deposited entry) |
| `nsteps` | sampler steps, 60 by default |
| `recycleSchedule` | the trunk's recycle depth per step: `none`, `low`, `medium` (the default), `high`, each also as `/flat`, `/front_loaded`, `/midpeak`, the `thinking_*` names, or a number for a fixed depth |
| `partialTrajectoryFractionSteps` | partial diffusion from this fraction of the schedule (`partial_trajectory_fraction_steps`); or `partialTBackbone`, `partialTLatent`, `couplePartialT` for upstream's other forms |
| `inverseFolding` | `true`: inverse folding of the input's backbone |
| `sampling` | upstream's sampler config: `bb_ca` and `local_latents`, each with `schedule`, `gt` (`p`, `clamp_val`) and `simulation_step_params` (`sampling_mode` `vf_tsr` - the released sampler, the default - `vf` or `sc`; `center_every_step`) |
| `metrics_tags` | upstream's tags, which decide which metrics `--metrics=` computes and which refolding `--refold` scores |

Field names are taken in upstream's snake case or in camel case. A spec in upstream's per-example shape takes only
`input`, `input_as_annotated_cif`, `contig` and `conditions`, and refuses any other field by name.

**Selections** are upstream's query language, evaluated as atomworks evaluates it: `sel('chain/res_name/res_id/atom_name')`
with `*`, lists (`[16-35,52-71]`) and ranges, joined by `or`, `and`, `not`, `|` and `&`, plus atomworks' derived
annotations (`has_nan_coord()`, ...). A nucleic acid's primed atom names (`C1'`) are written double-quoted. Residue
numbers are the input's own.

**Conditions** - every one RFD4-Proteina's editor offers:

| condition | values | |
|---|---|---|
| `C_CRD` | `true` / `false` | keep these atoms' coordinates |
| `C_CRDGRP` | a group id from 1 | internal coordinate groups: atoms that move together, shape kept |
| `C_SEQ` | `true` / `false` | keep the residue's identity |
| `C_SEQ_PROB_<token>` | a probability | sequence probabilities (they must sum to one where fully given) |
| `C_IDX`, `C_IDXGRP` | `true`/`false`, a group | indexed or unindexed motif, and its index groups (`group:` is read only under `C_IDX: false`) |
| `C_HOT` | `true` | hotspots the design must contact |
| `C_SEC` | `HELIX`, `SHEET` (or `STRAND`), `LOOP` | secondary structure |
| `C_CATH` | a CATH label, e.g. `3.40.50` | fold class |
| `C_CENTROID` | three numbers | a chain's centroid |
| `C_MCOORD` | `METAL`, `COORDINATING` | metal coordination |
| `C_RAS` | `BURIED`, `INTERMEDIATE`, `EXPOSED` | relative solvent accessibility |
| `C_HB` | `DONOR`, `ACCEPTOR`, `BOTH` | hydrogen bonds |
| `C_SALT` | `POSITIVE`, `NEGATIVE` | salt bridges |
| `C_PICATION` | `AROMATIC`, `CATION`, `BOTH` | pi-cation contacts |
| `C_PISTACK`, `C_HPHOB` | `true` | pi-stacking, hydrophobic contacts |
| `C_NA_SS_STATE` | `PAIR`, `LOOP` | nucleic-acid secondary structure (base pairs, `C_BP`, are read from an annotated input; a two-body condition cannot be written in a job) |
| `C_NTR`, `C_CTR` | `true` | terminus flags (accepted; this checkpoint reads neither) |

`gate-conditions.json`, `gate-conditions-interactions.json` and `gate-conditions-termini.json` set all of them on
1PRW. A job upstream would refuse is refused here in upstream's words, naming the check: an overlapping or
out-of-range segment, a duplicate segment name, an unknown condition or enum value, a coordinate group over a
`C_CRD` atom, sequence probabilities that do not sum, two preserved segments too far apart to be bonded, and the
rest of upstream's batch invariants.

## Flags

```
./cf-rfd4p --job=<spec.json|yaml> [--out=design.pdb] [options]
```

| flag | default | |
|---|---|---|
| `--job=<file>` | | the job (JSON or YAML) |
| `--example=<name>` | | which example of a spec holding several |
| `--out=<path>` | `design.pdb` | a `.cif` name writes mmCIF; design 2 on goes to `<stem>_2`, ... |
| `--designs=N` | 1 | N designs from one featurisation with the weights loaded once, each with its own noise (seed + design) |
| `--seed=N` | 0 | the job's seed, for the featuriser and the sampler alike |
| `--metrics=<file.json>` | | upstream's design metrics and pre-oracle filters, one file per design (below) |
| `--refold[=af3\|af2]` | `af3` | with `--metrics=`: refold each design that passes the filters (below) |
| `--int8=<bundle>` | fetched | the published int8 bundle, read from this directory |
| `--weights=<dir>` | | float32 weights exported from NVIDIA's checkpoint, instead of the bundle |
| `--weights-dir=<dir>` | `~/.cache/localfold` | where the bundle is kept, and downloaded to when absent |
| `--config=<config.json>` | the bundle's | the checkpoint's `config.json` |
| `--work-dir=<dir>` | `<job>.featurised` | where the featurised input is written |
| `--ccd-dir=<dir>` | `~/.cache/localfold/ccd` | where components fetched from the RCSB (for a raw structure's non-standard residues) are cached |
| `--exact` | | float32 throughout; the default is TF32 and f16 on the tensor cores (`--fast` is accepted and is the default) |
| `--no-fp8` | | on a card with FP8 tensor instructions (compute capability 8.9 on), the fast path without them |
| `--mem` | | device memory in use at each phase, and the largest scratch buffers |

`./cf-rfd4p <input dir> (--int8=<bundle> | --weights=<dir>) ...` folds an already featurised directory, and
`--oracle=`, `--gen-oracle=`, `--enc-oracle=`, `--generate=`, `--encoder=` and `--dump-sample=` compare the port with
its references stage by stage; they are described in [`dev/rfd4p.md`](../dev/rfd4p.md). The featuriser alone is
`cpp/rfd4p/featurise/rfd4p-featurise <out dir> --spec=<job> --generate --int8=<bundle>` (`--ccd=<file>` reads a
local CCD there).

## Outputs

- The design, PDB or mmCIF, with the input's own chain letters and residue numbering for anything kept from it, and
  aligned onto the input's frame where the job conditions coordinates. A multi-chain design is written as chains.
  Only generated and indexed residues are written (an unindexed motif's context tokens are not).
- The line printed per design: residues, atoms, steps and trunk passes, and the sampling time.
- `--metrics=<file.json>`: upstream's inline design metrics for each design, keyed as upstream keys them
  (`clash_metrics.frac_atoms_clashing_1p5A`, `sse_accuracy.overall_accuracy`, ...) - amino-acid composition, bond
  lengths, clashes, hotspot obedience, sequence and sequence-probability adherence, P-SEA secondary structure and its
  accuracy against `C_SEC`, the unindexed insertion mapping, sequence identity to the input, the motif RMSDs
  (`design_motif_allatom_rmsd`, its unindexed twin, `ca_rmsd_to_input`) - and the pre-oracle verdict, filter by
  filter. Which are computed follows the job's `metrics_tags`: an untagged job gets the composition and the
  unknown-residue filter alone.
- `--refold`: each design that passes the filters is refolded from its sequence with `./cf-af3` (or `./cf-af2` with
  `--refold=af2`, protein-only designs), which must be built beside `cf-rfd4p`, as upstream's evaluation refolds with
  AlphaFold 3 or 2. It writes `<design>.refold.json` - the oracle's confidences (`oracle.overall_plddt`,
  `oracle_ppi.min_ipae_coi`, ...), the design-against-refold RMSDs (`refolded_backbone_rmsd`, ...) and the pass
  criteria (`ppi.pass`, `motif_scaffold.pass`, `disco`, ...) under the job's refolding tags
  (`unconditional_refolding`, `ppi_refolding`, `dna_refolding`, `sm_binder_refolding`, `motif_scaffold_refolding`,
  `disco_refolding`, `apo_refolding`) - and, under `<design>_refold/`, the refold's job, files and structure.

## Weights and licence

RFD4-Proteina's weights are [BSD 3-Clause](https://huggingface.co/nvidia/RFD4-Proteina/blob/main/LICENSE) (the
Institute for Protein Design, University of Washington; released by NVIDIA). The port reads LocalFold's published
int8 bundle by default: int8 codes with a float16 scale a block of 64, decoded on the device, 331 MB of core shards
and 138 MB of encoder against 1,226 MB of float32. A design from it is a different sample from the float32
checkpoint's at the same seed (0.15 A of mean CA apart at matched settings), not a worse one. `--weights=<dir>` reads
float32 weights exported from NVIDIA's checkpoint instead.

## Accuracy

Against the CPU reference, stage by stage on the float32 checkpoint, the trunk's worst stage is 5.80e-07 with
`--exact` and 1.09e-03 on the default path. A design is a chain - consecutive CA-CA around 3.8 A - and keeps its
motif; inverse folding holds the input backbone to 0.0005 A. The sampler is chaotic, so a design reproduces at the
same seed on the same GPU and lands on another member of the distribution on another card.

## Speed

A 60-step generation, `--fast`, the `medium` recycle schedule, the warm design of `--designs=3`:

| | 128 tokens | 256 | 512 |
|---|---:|---:|---:|
| A100 | 1.25 s | 3.37 | 11.83 |
| RTX PRO 6000 | 0.74 | 1.97 | 8.34 |
| L4 | 3.04 | 13.31 | 56.26 |

At 100 tokens, 60 steps and 180 trunk passes on an A100 that is 1.24 s against PyTorch's 5.34 s, its compiled run's
warm design (4.3x). `--designs=N` pays for the weights once: about 0.27 s a design after the first on a short job.

## The gate

```
python3 rfd4p/gate.py [--only=<case or arm>] [--int8=<bundle dir>] [--tmp=<dir>] [--write]
```

Forty jobs through `./cf-rfd4p --job` from the published int8 bundle alone: the converged designs (each a chain,
each keeping its motif, each held to its recorded signature), the short jobs that each reach a part of the
featuriser, a two-chain design in PDB and mmCIF, `--designs=3`, an unindexed motif's residue count, and twenty-three
refusals by name. A baseline is one machine's; `--write` re-records it after a deliberate change. The byte-for-byte
gate against RFD4-Proteina's JavaScript reference is LocalFold's.

## Not supported

- Classifier-free guidance (`sampling.guidance_w` other than 1): upstream cannot run it on an RFD4 batch either.
- The guidance model (`contract_ca` and its kin), which needs a backward pass through the decoder.
- An input assembly that makes several copies of a chain, or places one by an operator other than "1".
- A sequence condition on a contig with no input structure: it could not apply, so it is refused rather than
  dropped.
- A comma between selection terms (`sel(a),sel(b)`): write `sel(a) | sel(b)` or `or`.
- A centroid of other than three numbers.
- Refolding: a covalently attached modifier, a non-standard polymer residue, two instances of one chain id, a ligand
  chain id that sorts before a polymer's, Rosetta's developability criterion, and a two-chain design under
  `motif_scaffold_refolding` with `--refold=af2`.
- `motif_rmsd_filter` and `insertion_rmsd_filter` read keys no upstream metric produces, so they are indeterminate.
- The terminus flags (`C_NTR`, `C_CTR`) are accepted and reach nothing this checkpoint reads.
