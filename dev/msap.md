# MSA Pairformer: development notes

Moved verbatim from `msap/README.md`, which is now the user reference (use, options, outputs, accuracy, speed). Kept
here in their original order: the options' history, the cheaper routes to the categorical Jacobian that were
measured and not taken, and what the `--fast` path does.

## Use (the precision option, as first written)

- `--exact` runs every activation float32: the reference arm the oracle checks the port with, ~4x slower. The default is the fast path - f16 activations into tensor-core GEMMs with f32 accumulation, the pair bf16 - called `--fast` below, and `--fast` is accepted as every port accepts it. (`--repeat=N`, a timing loop, was removed in 4224eb4; `--f32`, `--exact`'s older name, and `--pair-f32`, the pair alone in f32, were removed in 6809482.)

## Conservation and the categorical Jacobian: what did not survive measurement

No cheaper way to the categorical Jacobian survived measurement (5K9P, against all 20 amino acids at depth 512: correlation of the contact maps, and top-L long-range precision, 0.600 for the full Jacobian):
- **The exact one cannot be shortcut.** One pass already gives a whole slice J[n, a, :, :], so 20·L passes is the floor. A changed query token alters the layer-0 outer product only in pair row and column n, but the triangle multiplications spread it to every pair entry within the same layer, and the nonlinearities admit no superposition. A gradient Jacobian is not the categorical one, and costs as many passes either way.
- **Pruning rows by their fixed sequence weights does not work.** A row whose weights are negligible in every layer could be dropped exactly up to that mass, but the query-biased weights are diffuse: the 128 heaviest of 512 rows leave 65-75% of the mass behind.
- **A shallower MSA for the variants hurts.** 256 rows: correlation 0.80, precision 0.507. 128: 0.70, 0.387. 64: 0.52, 0.307.
- **Masking instead of mutating** (L passes, not 20·L) is poor: 0.47 and 0.240; a gap, 0.24 and 0.107.
- **Fewer amino acids** is the lever that works. `CERN` (the notebook's): 0.854 and 0.507. `AILKEDRS`: 0.945 and 0.587. `CEKLDRSA`: 0.935 and 0.560. `WGPY`: 0.736 and 0.360. One target, so the choice of eight wants more than one before it is a default.

## Speed and size: what the `--fast` path does

What the `--fast` path does (each step's numbers are in its commit message):
- **The pair is bf16** from its first value to the last layer, as ef2 keeps ESMFold2's (`--pair-f32` kept it f32, until 6809482). Contacts on 5CAJ move 7.8e-4 -> 3.2e-3 from the float32 reference, still inside the reference's own bf16 (5.3e-3).
- **The MSA transition's SwiGLU is fused into its up-projection** (`swiglu.cuh`). It is a GEMM shaped as cuBLAS's own kernel for this product, the gate applied in registers; the 3,712-wide intermediate never reaches memory. 133,632 rows: 2.61 ms against cuBLASLt plus the SwiGLU pass's 3.61.
- **The pair-weighted averaging's per-head sum is one GEMM a head** (`pwaHeadK`). It reads the values in place and gates them on the way out, at 149 TFLOPS where cuBLAS's per-(sequence, head) form ran 35. Values and gates come from one GEMM.
- **The query-biased outer product:**
  - k, left and right come from one f16 GEMM;
  - the scores LayerNorm k's halves on the fly;
  - the contraction reads both operands as they lie, a block of rows i at a time;
  - its projection, SwiGLU and residual are one kernel reading the product in place (`opmProjectK`).
- **Weights:** the MSA side's f32 weights are dropped after their f16 copies are made (338 MB).
- **Scratch:** the MSA side's scratch is given back before a short card's pair block, whose blocked triangle wants a whole operand plane (13.4 GB at 5,115).
- **Tried and not taken:** the transition in chunks small enough to stay in L2 (the GEMMs lose more than the cache gains).

The pair block (two triangle multiplications and a transition) is ef2's, unchanged. It is 21% of a 261-residue pass and 44% at 1,023.
