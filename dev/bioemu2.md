# BioEmu2: development notes

Moved verbatim from `bioemu2/README.md`, which is now the user reference (use, flags, outputs, accuracy, speed). Kept
here in their original order: the int8 blob's check, how the port is made fast, the notes beside the timings, and
what is not done.

## Held to the reference (the int8 blob)

The int8 blob decodes to af3-any-model's own dequantised values (`--compare-weights=<float32 dir>`, removed in 6809482: the worst
tensor's relRMS against float32 is 9.544e-3 on both sides, to four digits), so the int8 fold's residual - trunk
5e-3 to 7e-3, distogram 2.7e-2, denoiser 2.4e-2 at sigma 160 - is the quantisation, not this port. 🔴 A denoiser
output is compared over the REAL atoms: a padding atom's coordinates are undefined on both sides (under f16 its
state saturates where the reference's grows).

## How it is made fast

Two of these run in both paths, because they leave the arithmetic unchanged - the batching of samples and the
four-lane window attention; the other two are what `--fast` adds (f16/bf16 tensor cores and ef2's fused trunk kernels).

- **The samples go through each denoiser call together (both paths)**, and everything that depends on sigma alone - the single
  conditioning and every layer's conditioning projections, the atom side's too - is computed once a call on the T
  token rows: the atom stream is conditioned on its token's row broadcast to atoms, so its `cond_2` is the same for
  every atom of a token and every sample (an atom row reads it through a map; a padding atom reads a zero row, as the
  reference conditions it). Exact: the float32 oracle is unchanged by it.
- **The trunk's pair track is ef2's** (`--fast`) fused 256-channel kernels (`triangle256` / `transition256`, the
  ESMFold2 trunk's), each block's weights re-laid once into ef2's layout (`fasttrunk.cuh`; 🔴 the incoming
  triangle's a and b swap, because ef2's incoming contraction is `sum_k a[k][j] b[k][i]` and Boltz's
  `sum_k a[k][i] b[k][j]`): 494 tokens 7.4 -> 1.6 s for four passes.
- **The denoiser's GEMMs are f16** (`--fast`) on the tensor cores, their inputs written in f16 by the norm or gate before them,
  fc1 | fc2 one GEMM - except 🔴 **fc3, whose input is a SwiGLU product reaching 1.3e5** (f16 stops at 65,504: the
  first fold came back NaN), which takes bf16. fc1 | fc2's own outputs peak at 1,059 over a whole fold.
- The windowed atom attention splits each query's 128 keys over four lanes, merged by shuffles (both paths: the
  float32 kernel is the same four-lane form).

## Timings (the notes beside the table)

The first fold of a process also derives the re-laid trunk weights and the f16 mirrors; a resident `--serve`
process pays that once (6MRR's trunk 226 -> 100 ms warm, the warm fold byte-identical to the cold one). Without
`--fast` (float32 everywhere) 494 tokens is trunk 7.4 s and 81 ms a step. At 71 tokens the denoiser keeps the GPU
~90% busy at ~12 us a kernel - short kernels, not launch gaps - so a CUDA graph would win at most ~10% there.

## Not done

- The token attention is cuBLAS (per sample, a softmax kernel between): ~10 ms of a 58 ms step at 494 tokens.
  BioEmu2's token heads are 48 wide, which none of af3's flash kernels take.

## The README's earlier speed table (replaced 2026-11-16 by the head-to-head against each model's own code)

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
