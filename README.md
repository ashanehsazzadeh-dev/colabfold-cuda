# colabfold-cuda

Protein structure prediction on an NVIDIA GPU: AlphaFold 2, AlphaFold 3 and the models built on it, ESMFold2
and BioEmu2, as native CUDA programs. Each model is one command at the top of the checkout (`./cf-af3`, `./cf-af2`,
`./cf-ef2`, ...). You give it a sequence or an AlphaFold 3 job file and it writes a structure with its confidence
scores. It downloads the weights the first time, featurises the input and runs the alignment search if asked, all
in one process. Nothing else needs installing: no Python, no Node, no PyTorch or JAX.

These are the native backends of [LocalFold](https://github.com/sokrypton/localfold), whose web page and Colab
notebook fold through them. This repository also stands alone.

## What is here

| Command | What it runs | Source and reference |
|---|---|---|
| `./cf-af3` | AlphaFold 3 and eight models built on it: Boltz-2, Chai-1, Protenix-2, IntelliFold-2, RoseTTAFold3, OpenDDE, OpenBind-0, Mol-1. Proteins, DNA, RNA, ligands (CCD or SMILES), glycans, modified residues, covalent bonds, templates | [`af3/`](af3/README.md) |
| `./cf-af2` | AlphaFold 2: the five monomer models and the five multimer models | [`af2/`](af2/README.md) |
| `./cf-ef2` | ESMFold2 (600M and 300M): a fold from the sequence alone, no alignment | [`ef2/`](ef2/README.md) |
| `./cf-bioemu2` | BioEmu2: an ensemble of structures rather than one | [`bioemu2/`](bioemu2/README.md) |
| `./cf-rfd4p` | RFD4-Proteina, a design model | [`rfd4p/`](rfd4p/README.md) |
| `./cf-msap` | MSA Pairformer: residue contacts from an alignment | [`msap/`](msap/README.md) |
| `grad/train-of3` | Training (experimental): the backward pass of every port, and OpenFold3's training recipe for the AF3 lineage | [`grad/`](grad/README.md) |
| `grad/train-boltz2` | Training (experimental): Boltz-2's own recipe, its structure and confidence stages | [`grad/`](grad/README.md) |
| `grad/train-protenix` | Training (experimental): Protenix's own recipe for Protenix-2 | [`grad/`](grad/README.md) |
| `cf-af2 --relax` | AlphaFold 2's amber relax on the GPU; also an OpenMM plugin for molecular dynamics (omm) | [`omm/`](omm/README.md) |
| | ESM-C and ESM2, the language models ESMFold2 and Chai-1 read (a library) | [`plm/`](plm/README.md) |
| | The featurisers (a job JSON in, each port's input out), the weight fetcher, and the C++ shared with [colabfold-metal](https://github.com/sokrypton/colabfold-metal) | `cpp/` |

The commands are built into the top of the checkout. Each folder holds a method's source, its gate (`gate.py`) and
its README: every option, what each model takes, its outputs, its accuracy and its speed. Development notes are in
[`dev/`](dev/README.md).

## What you need

- **Linux with an NVIDIA GPU**, a T4 or newer (compute capability 7.5 and up: T4, A10, L4, A100, H100, RTX, Blackwell).
  `nvidia-smi` should list it.
- **The CUDA toolkit**, 12.x or 13.x, which provides `nvcc` and cuBLAS (`nvcc --version` to check), and a driver
  that supports it.
- **`g++`** with C++17 (g++ 9 or newer), and **`curl`** and **`gzip`** for the weight downloads and the alignment search.
- **Disk for the weights**, downloaded the first time a model is used into `~/.cache/localfold`: 74-117 MB for an
  AlphaFold 2 model, 290-800 MB for an AlphaFold 3-lineage model (Chai-1 adds 2.5 GB for its language model), about
  350 MB for ESMFold2's default model (its two large released models add 5.5 GB).
- Python 3 only to run the gates (the regression tests).

## Install

```
git clone https://github.com/sokrypton/colabfold-cuda
cd colabfold-cuda
bash build.sh                       # ./cf-af3, ./cf-af2 and ./cf-ef2 for the GPU in this machine
bash build.sh bioemu2 rfd4p msap    # the others, by name, when you want them
```

- A build takes a few minutes (about 3 on a many-core machine, longer on a two-core Colab VM). `build.sh` says what it
  is compiling and, at the end, which binaries are ready; if a build fails it prints the end of its log
  (`/tmp/localfold-cuda-build.log`).
- It rebuilds only what changed, so run it again after `git pull`.
- To build for other GPUs, or on a machine without one: `bash build.sh --archs="75 80 89"` (compute capabilities).
- The featurisers alone (no GPU, no CUDA toolkit): `bash build.sh featurise`.
- On Google Colab, `bash colab_setup.sh` builds `cf-af3`, `cf-af2` and `cf-ef2` and fetches their weights in one step
  (`--accept-model-terms=alphafold3` accepts AlphaFold 3's terms, below).

## Your first fold

```
./cf-af3 --job=fixtures/af3-jobs/kras_g12c_sotorasib.json --out=kras.pdb
SEQ=GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE     # 6MRR, 68 residues
./cf-af3 --sequence=$SEQ --model=boltz2 --search --out=6mrr.pdb
./cf-af2 --sequence=$SEQ --search --out=6mrr-af2.pdb
./cf-ef2 --sequence=$SEQ --out=6mrr-ef2.pdb
./cf-bioemu2 --sequence=$SEQ --samples=10 --out=6mrr-ensemble.pdb
```

- `--model=` picks the checkpoint, `--search` fetches alignments and templates from the ColabFold MMseqs2 server,
  and `--help` lists everything else.
- Besides the PDB (or mmCIF), a fold writes AlphaFold 3's confidence files: pLDDT, PAE, PDE, pTM and ipTM, and the
  ranking score.
- The KRAS job above takes about 1.6 s on an A100 once its weights are on disk.
- Many AF3 folds: `./cf-af3 --batch=<file>` folds every line (`<out.pdb> <input flags>`) in one process, and
  `./cf-af3 --serve=<dir>` keeps a model loaded so each `./cf-af3 --server=<dir> --job=...` is a warm fold (about
  0.5 s for a small protein).

## Speed

On an A100-SXM4-40GB, warm, against each model's own released code at matched settings; the ranges cover the lengths
in each README's table (68 to about 1,000 residues):

| Command | Reference | Speed-up |
|---|---|---:|
| `cf-af2` | ColabFold 1.6.3, plain JAX | 7.8-12x |
| `cf-af2` | ColabFold 1.6.3 with its fast kernels (colabfold-kernels 0.10) | 1.2-2.1x |
| `cf-af3 --model=af3` | AlphaFold 3 (JAX) | 4.1-4.5x |
| `cf-af3`, the other eight models | each model's PyTorch code (Boltz-2, Protenix-2, Chai-1, ...) | 3.1-91x |
| `cf-ef2` | biohub's `esm` package (PyTorch) | 1.9-11x |
| `cf-bioemu2` | BioEmu2 (PyTorch) | 4.3-8.9x |
| `cf-rfd4p` | RFD4-Proteina (PyTorch, compiled) | 5.6x |
| `cf-msap` | MSA Pairformer (PyTorch, bf16 with cuEquivariance) | 2.4-2.7x |

The per-length tables, settings and reference versions are in each README's Speed section. This repository's
binaries were last timed on 2026-11-30; the references in November 2026.

## Weights and their terms

A model's weights download the first time it is used, into `~/.cache/localfold` (or `--weights-dir=<dir>`), where
every binary - and LocalFold, and colabfold-metal on a Mac - finds the same copy. They come from the bundles LocalFold
publishes and from
[af3-any-model](https://huggingface.co/sokrypton/af3-any-model).

**The weights are not this repository's, and each carries its authors' licence.** Check it before any use beyond
research:

- **AlphaFold 3** is Google DeepMind's, for academic non-commercial use only. The first download asks you to accept
  the [terms](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md); passing
  `--accept-model-terms=alphafold3` (to `cf-af3` or `cpp/featurise/fetch-weights`) accepts them.
- **AlphaFold 2** is under DeepMind's
  [CC BY 4.0 parameters licence](https://github.com/google-deepmind/alphafold/blob/main/WEIGHTS_LICENSE).
- **RFD4-Proteina**'s weights are [BSD 3-Clause](https://huggingface.co/nvidia/RFD4-Proteina/blob/main/LICENSE) (the Institute for Protein Design, University of
  Washington; released by NVIDIA). It reads LocalFold's published int8 bundle (fetched the first time, or
  `--int8=`) or float32 weights exported from NVIDIA's checkpoint. See [`rfd4p/README.md`](rfd4p/README.md).

## Is it right? The gates

Every port is held to its reference, stage by stage, as its README and its development notes in `dev/` record. Each port also has a regression gate:
it folds a fixed set of cases, scores them against the deposited crystal structures in `fixtures/`, and holds each
to a recorded baseline.

```
python3 af3/gate.py       # all nine AF3-lineage models, ligands, nucleic acids, templates, a complex
python3 af2/gate.py
python3 ef2/gate.py
python3 bioemu2/gate.py
python3 rfd4p/gate.py     # forty RFD4-Proteina jobs from the published int8 bundle, and its refusals
bash grad/run_gates.sh    # the training graph (hours)
```

- A baseline is one machine's. These were recorded on an A100, and a fold does not reproduce to the last digit on
  another GPU.
- Each gate's `served` arm folds every case again on one long-running server, the way LocalFold's worker runs it,
  and requires the identical structure.
- `--write` re-records a baseline after a deliberate change.

## How it fits with LocalFold and colabfold-metal

- **LocalFold** carries this repository as its `cuda/` submodule. Its server and Colab notebook fold through these
  binaries.
- **The JavaScript references stay in LocalFold.** LocalFold's JavaScript featuriser is the reference the native
  featurisers are held to, byte for byte, by its `npm run test:featurise`. The JavaScript exporters, the ColabFold
  parity tools and the RFD4-Proteina gate stay there with it, so this repository has no JavaScript.
- **[colabfold-metal](https://github.com/sokrypton/colabfold-metal)** is the same set of ports for Apple silicon.
  `cpp/` is the same files, byte for byte, in both repositories, so a change to the featuriser merges from one to
  the other.

## Credits and licence

The code is [Beerware](LICENSE). It grew inside LocalFold, so its history and its authors are LocalFold's.

The models are their authors'. The ports were checked against
[af3-any-model](https://github.com/sokrypton/alphafold3), which runs these models on one JAX code base, and against
each model's own released code. For the method, cite the original publications, starting with AlphaFold:

> Jumper J, et al. Highly accurate protein structure prediction with AlphaFold. *Nature* 596, 583–589 (2021).

The `--search` alignments come from the ColabFold MMseqs2 server (`--msa-server=<url>` names another):

> Mirdita M, et al. ColabFold: making protein folding accessible to all. *Nature Methods* 19, 679–682 (2022).
