# Re-timing each model's fastest reference (December 2026)

How every "model's own code" and "+ Anthropic kit" number in the all-atom comparison was produced, so anyone can
re-run it. Scripts and inputs are in `scripts/`. Results, with every arm that was tried, are in `RESULTS.md`.

## What is compared

- **Model's own code**: each model's released code, run with every speed option its authors document (custom
  kernels, fused LayerNorm, bf16, TF32 where it is a documented switch), in an environment where those options
  actually load. Nothing from the Anthropic kit unless the model's own code itself ships it (Mol-1's
  `flashpairformer` option uses the kit's `opt_core`, which Mol-1's `requirements.txt` pins).
- **+ Anthropic kit**: the model under `anthropics/uplifting-biomolecular-modeling` at commit `f4f62fa`, installed
  by each kit's route C (a Python venv, no Docker), in mode `fast` (the kit's default) and `exact` (identical
  outputs). Only for models with a kit at a matching upstream version.
- **ESMFold2.1**: `esm` 3.5.1 already contains the kit's work and more, so it has one row.

## Settings (every model, every arm)

- 512-token protein, single sequence (`seq.txt`), no templates.
- 4 trunk passes (3 recycles), 200 diffusion steps, 1 diffusion sample.
- **Warm fold**: the second prediction in one process, timed at the model's own boundary (below), CUDA-synchronised.
- **End to end**: one fresh process, launch to saved files, with compile caches already filled.
- GPUs: NVIDIA A100-SXM4-40GB (x86-64, driver 580) and NVIDIA GH200 480GB (aarch64, driver 580). Nothing else on
  the GPU during a timing.

## Where each time is read

| model | warm-fold boundary | how it is read |
|---|---|---|
| Boltz-2 | `Boltz2.predict_step` | stock: `boltz_run.py` prints `H2H predict_step`; kit: its `PHASE … total_s` line (same boundary) |
| Chai-1 | `run_folding_on_context` | stock: `chai_fair.py`; kit: its `FORWARD … forward_s` line (same boundary) |
| RF3 | the trainer's `validation_step` | `rf3_run.py` (our older foundry checkout) and `rf3_kit_run.py` (kit pin) |
| OpenDDE v1 | OpenDDE's own `Model forward time` | second seed |
| Mol-1 | Mol-1's own `Model forward time` | second seed |
| IntelliFold-2 | `predict_and_save` | `if2_timed.py`, second seed |

## Per model

### Boltz-2 (Boltz 2.2.1)
- Own code: Boltz 2.2.1 with its cuEquivariance kernels (`boltz predict` without `--no_kernels`).
- Kit: `boltz2` kit, venv per its STOCK.md (torch 2.12.0+cu130, cuEquivariance 0.10). `b2run.sh` runs
  `fast`, `exact` and `off` with `--seeds 1,2`. All 28 levers report `state=on`.

### Chai-1 (chai-lab 0.6.1)
- Own code: chai-lab 0.6.1, `low_memory=False` (`chai_fair.py`).
- Kit: `chai1` kit, venv per its STOCK.md (torch 2.13.0+cu130). Needs the CUDA 13.0 headers
  (`cuda-cudart-dev-13-0`, `cuda-crt-13-0`, unpacked from NVIDIA's apt repository into a private folder;
  `CUDA_HOME` points there).
- **The compiled denoiser step needs a package built for the sample count in use**:
  `python -m chai1_opt.warm_aoti --mode fast --crops 512 --num-diffn-samples 1` (`c1_aoti1.sh`). The kit's
  `run.sh warm` builds 5-sample packages only, which a 1-sample fold never matches. Without the 1-sample package
  the A100 runs the eager step, and the GH200 compiles in every process (about 60 s each).

### RoseTTAFold3 (foundry)
- Own code: RF3 at the kit's pinned commit `4010e3e2` with cuEquivariance 0.11.1 (the kit's stock interpreter),
  `rf3_kit.py stock`. RF3 uses cuEquivariance automatically when importable (`foundry.SHOULD_USE_CUEQUIVARIANCE`
  is checked to be `True`). Also measured on our older checkout `0d0b0ba` with cuEquivariance 0.14 (`rf3_cueq.py`):
  same time.
- Kit: `rosettafold3` kit (`rf3kit_build.sh`); timed through RF3's own CLI with `ROSETTAFOLD3_OPT=<mode>`, as
  the kit README documents (`rf3_kit.py fast|exact`).

### OpenDDE v1 (`opendde.pt`)
- Own code: OpenDDE 1.1.0 with `--trimul_kernel cuequivariance --triatt_kernel cuequivariance -d bf16` and
  `LAYERNORM_TYPE=fast_layernorm` (`opendde_fastln.py`). OpenDDE's own docs and the kit name bf16 and the fused
  LayerNorm as its two speed settings. OpenDDE-Kernel accelerates v2 checkpoints only (its docs), so v1 cannot
  use it.
- Kit: `opendde` kit 1.1.1 (`oddekit.sh`). The kit's own `off` arm (stock 1.1.1 + bf16 + fused LayerNorm) agrees
  with the own-code number.

### Mol-1
- Own code, in Mol-1's own environment (`mol1_build.sh`): torch 2.12.0+cu130, cuEquivariance 0.10, `opt_core` at
  `f4f62fa` (all from Mol-1's `requirements.txt`), `pip install -e .`. Fused LayerNorm on (`LAYERNORM_TYPE` unset;
  built with CUDA 13.0 `nvcc`). `mol doctor` must show `triangle_*=auto resolves to: cuequivariance` and
  `opt_core (FlashPairformer TMK3): importable`. Arms (`mol1_fast.py`): `default`, `fpf`
  (`--trimul_kernel flashpairformer --triatt_kernel triattention`, Mol-1's docs/kernels.md "faster") and
  `fpf_tf32` (+ `--enable_tf32 true`). The fastest arm is the row.
- No kit.

### IntelliFold-2 (PyTorch, `run_intellifold.py --model v2`)
- Own code with the two kernels its docs/kernels.md provides: `LAYERNORM_TYPE=fast_layernorm` and
  `USE_DEEPSPEED_EVO_ATTENTION=true` with `CUTLASS_PATH` at CUTLASS v3.5.1 (`if2_fast.py`). Needs `deepspeed`,
  `setuptools` and `ninja` in the environment; the log must show `fastfold_layer_norm_cuda` and the
  `evoformer_attn` extension being built and loaded.
- No kit. (IntelliFold's JAX engine is not used here; the JAX comparison is ColabFold (JAX).)

## The GH200 (ARM) fixes

All of these exist only because the GH200 is an ARM machine. Without them it would run less optimised code than
an x86 machine.

1. **cuEquivariance on ARM**: the aarch64 wheels exist for every version 0.8–0.14, but `cuequivariance_ops_torch`
   fails to import unless `nvidia/cu13/lib` (holding `libnvrtc.so.13`) is on `LD_LIBRARY_PATH`. Code with an
   `import … except: use PyTorch` fallback then runs without it silently. Every venv's `activate` exports that path.
2. **Mol-1's packaging** installs cuEquivariance only for `platform_machine == 'x86_64'`. Install it from
   `requirements.txt`, which has no marker.
3. **The kit's Hopper kernels ship as x86-64 binaries only** (triangle attention and multiplication `sm90a`, flash
   transition, exact DiT attention). They were rebuilt on the GH200 from the kit's own sources and build scripts
   (`armbuild*.sh`): CUDA 13.0 toolkit (runfile, private prefix), CUTLASS 4.2.0 headers, ninja. Each new binary is
   registered with the kit's own `tools/binary_sums.py --write` (its documented step after a rebuild) and must pass
   the kit's load-time check. The exact DiT kernel's build refuses binaries that embed the home path, so it was
   built with `HOME=/tmp/h`. Its bit-exactness check against PyTorch SDPA still passes (`bit_equal_vs_sdpa True`,
   `digest_match True`).
4. **GCC 11 cannot compile torch's ARMv9 flags** (`-march=armv9-a+sve2…`), so Chai-1's compiled step failed. g++-12
   is installed alongside, with `CXX=g++-12 CC=gcc-12` in the kit venvs.
5. **The OpenDDE kit pins an x86 torch wheel**. On ARM the same torch version, 2.7.1, is used from its CUDA 12.8
   build, the only aarch64 build published.

Two things remain refused on ARM, and neither is on the path a 512-token fold takes on Hopper:
- the kit's generic `triattn_native` package, whose self-test vectors differ on ARM;
- `fast_layernorm_ext`, which the kit release does not ship at all, on any machine.

## The A100 fixes
- Chai-1: the 1-sample compiled-step package (above).
- RF3: cuEquivariance was missing from the environment although RF3 declares it.
- OpenDDE and Mol-1: the earlier baselines forced `LAYERNORM_TYPE=torch`.
- Mol-1: it ran in another model's environment, without cuEquivariance, FlashPairformer or triattention.
- IntelliFold-2: the fused LayerNorm and DeepSpeed attention were off. The environment also lacked `setuptools`
  for its build.
