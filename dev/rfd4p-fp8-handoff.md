# rfd4p on FP8: what to test (handoff, 2026-11-13)

Written on the Mac after the DGX Spark work ended. The Spark was a shared box (another person's jobs ran on its GPU),
so we stopped using it. Every number below comes from that box, and the second half was never validated. **Run these
tests on Colab.**

## What there is

| | where | state |
|---|---|---|
| FP8 pair transition | `main`, `53e1958` | validated on GB10: gate, timing, designability |
| FP8 triangle projections | tag `archive/rfd4p-fp8-tri`, `df06747` (on top of `53e1958`) | **builds; not validated at all** |
| `designability.py` | `dev/tools/rfd4p/` | design → refold with cf-ef2 → scRMSD, switch on against off |
| `ab.sh` | `dev/tools/rfd4p/` | sampling time, switch on against off, interleaved |
| `fp8check.cu` | `dev/tools/rfd4p/` | standalone check of the cuBLASLt FP8 epilogue semantics the code relies on |

The code is in `rfd4p/src/fp8.cuh`, with call sites in `trunk.cuh` (`pairReprUpdate`, `triangleT`) and `rfd4p.cu`
(`PAIRS_ALL_LIVE`, which is set from the token mask once per design).

**When the FP8 paths run:**
- the card has FP8 tensor instructions: `fp8Tensor()` in `af3/src/common.cuh`, i.e. compute capability ≥ 8.9 and
  no `--no-fp8` on the command line;
- the run uses **`--fast`**, which gives f16 pair storage;
- P and hidden are multiples of 16.

The switches, all on by default where the card qualifies (2026-11-16: the environment variables this handoff was written
with became one flag; the WIP branch below still reads its own):
- `--no-fp8` turns off the transition, with every other FP8 form the card would take (`fp8Tensor()` false; it was
  `LOCALFOLD_RFD4_FP8=0`, which turned off the transition alone);
- `LOCALFOLD_RFD4_TRI_FP8=0` turns off the triangle (WIP branch `archive/rfd4p-fp8-tri` only);
- the max|h| print (`LOCALFOLD_RFD4_FP8_AMAX=1`) is deleted: step 3 below puts it back for a measurement.

**Colab cards:**
- With FP8: **L4 (sm_89)**, H100 (sm_90), RTX PRO 6000 (sm_120).
- Without FP8: A100 (sm_80) and T4 (sm_75). There the FP8 code must be completely inert.

Use the L4 first, since it is the most common card. Repeat on H100 or RTX PRO 6000 if one is available: the
cuBLASLt heuristics pick different kernels per architecture.

### The Spark's numbers (GB10, for comparison, not as bars)

An unconditioned monomer, 60 steps, `--fast`; time for the warm design.

| tokens | transition off | transition on | NVIDIA rfd4proteinacpp (bf16) |
|---:|---:|---:|---:|
| 128 | 5.39 s | 4.65 | 4.40 |
| 256 | 19.90 | 16.91 | 18.0 |
| 512 | 79.2 | 67.1 | 72.9 |

- **Transition designability at 256 tokens** (ESMFold2-Fast on ESM-C 6B refolds, scRMSD < 2 Å): 21/24 off and 22/24 on,
  then 14/16 off and 13/16 on in a second run. Overall 35/40 both ways, with medians 0.60/0.57 and 0.73/0.58 Å.
- **max|h|** stayed ≤ 5.6 over a whole 256-token generation. The scale is 16, and e4m3's maximum is 448.
- **Triangle on top of the transition:** about 9-20% faster at 128 and 256 tokens. That was measured while another
  job shared the GPU, so it is untrustworthy. Its accuracy run was cut short.

## Tests

Build with `bash build.sh rfd4p` (and `ef2` for the refolds). The rfd4p bundle is fetched to
`~/.cache/localfold/model-rfd4p-int8` on the first run, or explicitly with `cpp/featurise/fetch-weights rfd4p`.
Write each result into the report section at the bottom.

### A. On a card WITHOUT FP8 (A100 or T4): the change must be invisible

1. **Builds everywhere.** Build both `main` and `archive/rfd4p-fp8-tri` for the card, and also with
   `bash build.sh --archs="75 80 89 90 120" rfd4p`. This compiles the FP8 code for targets the card cannot
   run. Colab's nvcc is CUDA 13, and `fp8.cuh` uses `cuda_fp8.h` and the `__nv_fp8x2_e4m3` packing in `ops.cuh`'s
   `store4`. A build failure on any architecture blocks the change.
2. **Bit-identical to before.**
   - Build `a89cf65` (`main` before the change), `53e1958` and `df06747`.
   - Run the same two jobs with `--seed=0`, once with `--fast` and once without:
     - `{"contig":"a1:150-150P","nsteps":20}`;
     - one gate design with a motif.
   - `cmp` the PDBs. All three commits must agree byte for byte, because nothing new runs below sm_89.
   - If they differ, the most likely cause is the `layerNormIn`/`triangle` template plumbing (`TN`/`TI`) or the
     `norm8` buffer.
3. **`python3 rfd4p/gate.py`** on `main` passes against this machine's baseline, served arm included. Do not use
   `--write`.

### B. On an FP8 card (L4 first)

1. **The library does what the code assumes.**
   ```
   nvcc -arch=sm_89 -o /tmp/fp8check dev/tools/rfd4p/fp8check.cu -lcublasLt && /tmp/fp8check
   ```
   (Use `-arch=sm_90` or `sm_120` on the other cards.)
   - `store4 bytes decode` must print `1 2 3 4`.
   - At both scales, the relRMS **against `scale*relu(aAB+b)`** must be small (e4m3 rounding, a few percent at
     most) and much smaller than against the other form.
   - If it is the other way round on this architecture, the transition's bias would be scaled wrongly. Stop and report.
2. **The gate, with FP8 on.**
   - Run `python3 rfd4p/gate.py` on `main`, and again with `--no-fp8` on every fold.
   - FP8 is an approximation and the sampler is chaotic, so signatures (CA-CA mean, motif RMSD) will move.
     Signature moves are expected and are not failures.
   - **What must hold in both arms:** every design is a chain, every motif is kept under 1 Å, the coverage jobs fold,
     the checks pass and the refusals refuse.
   - Treat a structural failure (not a chain, motif lost, crash, NaN) as a bug. Record which case failed.
3. **Activation range.** Put back the max|h| print (`transitionFp8Run`'s `amax` arm in `rfd4p/src/fp8.cuh` before
   2026-11-16: cuBLASLt's amax of the up projection, printed a call), run a 512-token design and record the largest
   max|h| in the output. It must stay far below 28, which is 448 / 16. If it gets anywhere near, `H_SCALE` in `fp8.cuh` is wrong for
   this card's numerics.
4. **Speed.** Run `bash dev/tools/rfd4p/ab.sh` with the default switch and lengths 128, 256 and 512. Report the on and
   off times per length.
   - If the card is busy, `nvidia-smi` first: no other processes.
   - FP8 was a win at every length on the GB10. Report a loss on this card even if it is small, because the
     transition might then need a per-card gate.
5. **Designability of the transition.**
   ```
   cpp/featurise/fetch-weights ef2-fast          # ESMFold2-Fast and ESM-C 6B, af3-any-model's blobs (~6.2 GB)
   python3 dev/tools/rfd4p/designability.py /tmp/dsg 256:24,128:16
   ```
   - The Spark used ESMFold2-Fast on ESM-C 6B, which `fetch-weights ef2-fast` now downloads as published.
   - The 600M refolder is fine here (`--ef2-trunk=<fold dir> --ef2-tower=<esmc dir>` from `fetch-weights ef2-fast-600m`). The comparison is on against off **with the same refolder**, not against the
     Spark's absolute numbers.
   - **Pass:** the designable count and median scRMSD of "on" are within noise of "off". At n=24, a gap of 2-3 designs
     is noise; a gap of 6 or more is not.
   - If it is borderline, run a second seed (third positional argument) and pool the two runs.
6. **The WIP triangle, the main open item.** Run `git checkout archive/rfd4p-fp8-tri && bash build.sh rfd4p`, then:
   - **(a)** Run B2's gate with the triangle on (the default) and with `LOCALFOLD_RFD4_TRI_FP8=0`. Same pass rule:
     structural checks only.
     - The triangle has two forms: the long form at 200 tokens and up (rows ≥ 40000), the short form below. Make
       sure at least one gate case of each size passes.
     - The masked-pair path (`PAIRS_ALL_LIVE` false: binders, motifs, multi-chain) is the riskiest. Note which gate
       cases take it.
   - **(b)** Time the triangle with the transition on in both arms: that branch's `dev/tools/rfd4p/ab.sh` takes the
       variable's name (`bash dev/tools/rfd4p/ab.sh LOCALFOLD_RFD4_TRI_FP8`); on `main` the script takes the off arm's flag.
   - **(c)** Likewise that branch's `ARMVAR=LOCALFOLD_RFD4_TRI_FP8 python3 dev/tools/rfd4p/designability.py /tmp/dsgt
       256:24,128:16` (on `main`, `--arm-flag=<flag>` names a flag), with the same pass rule as B5. Run two seeds if the first
       is not clear-cut.
   - **(d)** Report one of two outcomes:
     - **Merge candidate:** structural checks pass, designability is within noise, and the time gained is clear.
     - **Not merged:** say which of the three failed. If the triangle loses accuracy, the most likely suspects are
       the e4m3 `xNorm8` into the fused a/b/gate projection, and linear_z's input scale. Both are in
       `linearPlanes8` / `linear8`.
7. **Optional, the same card:** `main` also carries FP8 in cf-ef2 (`transitionUpF8K`) and in the ESM-C tower GEMMs
   (`plm`), also measured only on the GB10. `python3 ef2/gate.py` on an FP8 card, with and without `--no-fp8`,
   would give them a second card.

### Rules

- **Do not merge `archive/rfd4p-fp8-tri` into `main`.** Report, and the user decides.
- Do not `--write` any gate baseline from an FP8 arm.
- Commit fixes and results to the WIP branch, or to a new branch off `main` for a fix to the shipped transition.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Report

### 2026-11-14, Colab: RTX PRO 6000 Blackwell (sm_120) and L4 (sm_89), driver 580.82.07, CUDA 13.0

Run from the A100 box through the Colab CLI, with the speed pass of the same day (dev/rfd4p.md, "The second round") under
both arms. The L4 session was reclaimed after its timing rounds, so the L4 has timings only.

- **B1 (library semantics), L4:** `store4 bytes decode: 1 2 3 4`; relRMS against `scale*relu(aAB+b)` 0.0263 at both
  scales, against the other form 0.7176 at scale 16. As assumed.
- **B2 (gate, transition on), RTX PRO 6000:** every structural bar holds; signatures move against the A100's baseline,
  as expected on another card.
- **B3 (activation range), RTX PRO 6000, 512 tokens:** largest max|h| **6.83** (limit 28).
- **B4 (transition speed), 60 steps, warm design:**

  | | 128 | 256 | 512 |
  |---|---:|---:|---:|
  | RTX PRO 6000, FP8 off | 0.86 s | 2.51 | 11.16 |
  | RTX PRO 6000, transition on | 0.81 | 2.28 | 10.53 |
  | L4, FP8 off | 4.11 | 18.01 | 73.99 |
  | L4, transition on | 4.08 | 17.95 | 73.95 |

  (After the f16 transition took cuBLASLt epilogues too: before that the L4's f16 arm was 4.66 / 20.24 / 83.89.) A win
  on the RTX PRO 6000, nothing on the L4 - not a loss, so no per-card gate.
- **B6 (the WIP triangle): NOT MERGED.**
  - (a) **The gate fails: 27 of 40 jobs die** with `no cuBLASLt FP8 algorithm for 4489 x 1024 x 384` - the planes
    projection (`linearPlanes8`, m = pairs) wants the pair count, and its leading dimension, to divide by 16, so any
    token count that is not a multiple of four is refused. Two calls (a multiple of 16, then the last 16 rows) into
    the same buffer still fail, because the leading dimension is still the pair count. It needs planes at a padded
    stride, followed through `gatePlanes` and the contraction's batch stride.
  - (b) Speed, transition on in both arms: RTX PRO 6000 0.81 -> 0.73 s at 128, 2.28 -> 2.00 at 256, 10.53 -> 9.74
    at 512; L4 3.93 -> 3.35, 16.69 -> 14.47, 68.36 -> 59.81.
  - (c) Designability, RTX PRO 6000, ESMFold2-Fast on ESM-C 6B, one seed: triangle on 14/24 (median 0.85 A) against
    off 15/24 (1.33) at 256; 12/16 (0.52) against 13/16 (0.39) at 128. All FP8 on against all off: 14/24 against
    16/24, 12/16 against 12/16. Within noise, never ahead - a second seed is owed before it is called either way.

### 2026-11-14, later the same day: the triangle is superseded

- **The "no algorithm" refusal is about divisibility by 16** of the row count AND the leading dimension. Padding the
  planes to a multiple of 16 pairs (stride and row count, the norm buffers 16 rows long) fixes it: with that, the
  gate passes structurally with the triangle on, on the RTX PRO 6000 and at 127 / 255 / 301 tokens on an L4.
- **The same padding was owed to the f16 path** (cuBLAS's `align1` kernels: 127 tokens 34% dearer than 128 on an
  A100), and is on `main` for it.
- **A fused f16 input kernel (`triin.cuh`, af3's tiled GEMM at these widths) beats the FP8 projections** on the
  RTX PRO 6000, transition on in both: 0.74 against 0.75 s at 128 tokens, 1.97 against 2.00 at 256, 3.04 against
  3.33 at 301, 8.34 against 9.49 at 512. So the branch is not merged and need not be: nothing is left for it to
  win there. Not measured: the same comparison on an L4, where the FP8 triangle was worth 13% over the cuBLAS f16
  path and the fused kernel has not been timed.
