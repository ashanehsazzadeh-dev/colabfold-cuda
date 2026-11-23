# Development notes

Each port's `README.md` is its user reference: what it runs, its flags, its outputs, its accuracy and speed. The
files here are the development half - what was measured, tried and not taken, the traps each port paid for, and what
is open - kept as measurement logs.

| file | |
|---|---|
| [`af3.md`](af3.md) | AlphaFold 3 and the models built on it (`af3/`) |
| [`af2.md`](af2.md) | AlphaFold 2, monomer and multimer (`af2/`) |
| [`ef2.md`](ef2.md) | ESMFold2 (`ef2/`) |
| [`rfd4p.md`](rfd4p.md) | RFD4-Proteina (`rfd4p/`): its references, speed rounds, traps and open items |
| [`rfd4p-fp8-handoff.md`](rfd4p-fp8-handoff.md) | RFD4-Proteina on FP8: the transition and triangle forms, and what to test |
| [`bioemu2.md`](bioemu2.md) | BioEmu2 (`bioemu2/`): how it is made fast, and what is not done |
| [`msap.md`](msap.md) | MSA Pairformer (`msap/`): the fast path, and the Jacobian shortcuts that did not hold |
| [`omm.md`](omm.md) | omm (`omm/`): OpenMM's nonbonded forces on CUDA - the cuPotential reference, its environment here, the ESP reference |
| [`cuda-to-metal.md`](cuda-to-metal.md) | what the CUDA ports learned that the Metal ports may want (2026-10-15, from LocalFold's docs) |
| [`pallas-handoff.md`](pallas-handoff.md) | the brief for bringing ColabFold's Pallas/JAX AF2 kernels up to the CUDA AF2 (from LocalFold's docs) |

The gates are each port's `gate.py` (`python3 <port>/gate.py`; `served.py` and `gate_baseline.py` at the top are
shared by them), and the training graph's are `grad/run_gates.sh`. Training - the backward pass of every port and
the training recipes - has its own reference, [`grad/README.md`](../grad/README.md). How to work in this repository,
and the traps that repeat across ports, are in [`CLAUDE.md`](../CLAUDE.md).

[`dev/tools/`](tools/) holds the development scripts that serve only these ports, moved from LocalFold's `tools/` on
2026-11-16 - none of them imports LocalFold:

| script | |
|---|---|
| `dev/tools/check-multigpu.py` | one AF3 fold across several GPUs (`cf-af3 --gpus=N`): correctness against the one-GPU fold, then scaling |
| `dev/tools/export_chai1_structure_pair.py`, `dev/tools/add_chai1_structure_to_blob.py` | chai-1's structure token-pair weights out of chai-lab, and into af3-any-model's chai1 blobs (`dev/af3.md`) |
| `dev/tools/export_msap.py` | MSA Pairformer's weights in ESMFold2's names and layouts (`msap/README.md`) |
| `dev/tools/oracle/dump_msap.py`, `dev/tools/oracle/dump_msap_variants.py` | MSA Pairformer's reference tensors, and its conservation and categorical Jacobian (`msap/README.md`) |
| `dev/tools/oracle/dump_rfd4p.py`, `dev/tools/oracle/dump_batch_cpu.py` | RFD4-Proteina's PyTorch oracle and its CPU input-pipeline batch (`dev/rfd4p.md`) |

Still in LocalFold, because they import its JavaScript or read its bundles: its `tools/native-ref/` (`ef2/export_weights.mjs`, the float32
ESMFold2 directory `cf-ef2 --weights=` reads; `af3/export-block.mjs`, `af3/export-pairformer.mjs`),
`tools/gpu/fold-crosslinks.js` (the WebGPU crosslink folds `dev/af3.md` compares against), and
`tools/oracle/dump_chai1_denoise.py` and `tools/esmc/probe-esmfold2-msa-encoder.py`, which read and write
LocalFold's bundles and dumps.
