# mfold — development notes

The user reference is [`mfold/README.md`](../mfold/README.md): every option, what the port takes, its accuracy and
its speed. This file is the development half — what was measured, what was tried, and what is left.

## What the port is

MarinFold is a 1.47 B Qwen3 decoder that writes a contacts-v1 document. The port runs its **pairwise** readout,
which its own inference code defaults to and says reproduces the published numbers. The whole computation is one
prefill of `2L + 8` tokens and one batched step of `L` rows against the shared cache — see the README.

The shape of that step is why `af3/src/flash.cuh` is not used: every row shares the prefix and sees exactly one
further slot of its own, which is not flash's mask, and the longest sequence here is `2L + 9` tokens, so the whole
score matrix is a few MB. A plain kernel is exact, obvious and fast enough.

## The three bugs, and how each was found

None of them was found by reading the code. All three came out of bisecting against the reference, in this order:

1. **The model, against transformers on the same tokens** (`cf-mfold --ids=…`): top logits agreed to four decimal
   places. That cleared the 24 blocks, the per-head q/k norm and the llama3 rotation in one step, and moved the
   search to the readout.
2. **`lp1` and `lp2`, against MarinFold's own backend on the same prompt** (`cf-mfold --probe=…`): correlation 0.998
   and 0.9994. That cleared the readout too — and scoring those same arrays reproduced the Python end-to-end number
   exactly (0.7333 against 0.7333). So the fault had to be in the port's own prompt or its buffers.
3. **The buffers.** `logits` was sized for the step's `L` rows while the prefill writes `P = 2L + 8` of them, so the
   prefill scribbled over `lp1`, `lp2` and the accumulator that follows it in the allocation. The accumulator was
   being zeroed and then overwritten with garbage before anything was added to it.

🔴 **THE FIRST TWO FIXES WERE GUESSES AND NEITHER WAS THE BUG.** A shared-memory race between a softmax's maximum and
its denominator, and the rotation applied at the cache slot instead of the position — both were real defects, both
are fixed, and neither moved the score at all (0.2000 before, 0.2000 after). The score only moved when the
measurement pointed at the buffer. Bisect first.

## Speed

Profiled with `nsys` at 400 residues. The first version of the attention kernel was **97.7% of all GPU time**, the
GEMMs 1.9%. It recomputed every dot product for the softmax's second pass and accumulated the output with `D`
shared-memory `atomicAdd`s a key a thread — 670 M contended atomics a call. Rewritten as one online-softmax pass
with the output in a register and the K tile staged in shared memory (padded row stride, so the dot is free of bank
conflicts):

| residues | before | after | |
|---:|---:|---:|---:|
| 50 | 0.060 s | 0.040 s | 1.5x |
| 100 | 0.100 s | 0.050 s | 2.0x |
| 200 | 0.260 s | 0.080 s | 3.2x |
| 400 | 0.850 s | 0.180 s | 4.7x |
| 800 | 3.130 s | 0.500 s | 6.3x |

Every gate case is unchanged to the digit; `lp1`/`lp2` move by at most 5e-5, which is float reassociation.

### The two levers left, both measured

- **Start-up, 0.57 s, of which 0.40 s is reading the 5.9 GB float32 weight file** (14.2 GB/s, measured with `dd` on a
  warm page cache). Two ways down: f16 on disk, which halves it but needs a dtype in the `model.idx` format, which is
  float32 and int32 today; or the resident server (`serveJobs`, `common.cuh`), which pays it once for a whole sweep.
  For 58 proteins that is 35 s against 3.5 s, and CLAUDE.md wants a served arm in the gate anyway.
- **Attention is still 88% of compute and is memory-bound.** Every (row, head) block re-reads K and V: about 5.4 GB a
  call at 400 residues, against a measured 133 ms, which is roughly the card's bandwidth for that traffic. Blocking
  several query rows into one block divides the traffic by the row count — the standard flash structure, predicted
  4-6x on the kernel. It is worth doing for long proteins and for sweeps of thousands; at the 60-300 residues this
  has been used on, attention is about 6% of wall time and the weight file is ten times bigger.

Neither is a kernel-tuning problem. The arithmetic was never the cost: at 400 residues the whole forward is about
0.9 TFLOP, which this card does in milliseconds.

## What is left

- The **rollout** readout (100 sampled completions voted into a map). It needs an incremental decoder with a KV cache
  that grows, top-p/top-k/temperature sampling, a device uniform RNG (only a Gaussian counter-hash exists here, and
  cuRAND is not linked) and the vote aggregation. MarinFold's own code says pairwise beats it, so this is not
  obviously worth building — measure the two against each other on hard targets first.
- A **served** arm in the gate, once the port grows `--serve`. 🔴 The repository's loudest trap applies directly:
  never key a cross-job cache on an address. This port's KV cache is sized per protein and allocated per job, so a
  resident server must forget it at the start of each one.
- **f16 weights**, which would halve both the file and the GEMMs' memory traffic. The `model.idx` format would need a
  dtype; `loadBundle` already reads f16 blobs, so the other route is to publish a bundle instead.
