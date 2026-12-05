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
  warm page cache). **Done, by `--batch`**: every record of a FASTA in one process, 58 proteins in 2.75 s against 35 s
  one at a time, output bit-identical. What is left of this lever is f16 on disk (halves the read, but needs a dtype
  in the `model.idx` format, which is float32 and int32 today) and `--serve` for the worker protocol, which CLAUDE.md
  wants a gate arm for.
- **Attention is memory-bound and is what is left**: 88% of compute at 400 residues, 68% over the 58-protein sweep
  (1.21 s of its 1.79 s). Every (row, head) block re-reads K and V — about 5.4 GB a call at 400 residues, which is
  roughly the card's bandwidth for the 133 ms measured — and the four query heads that share a key/value head read
  the same bytes four times over. Blocking several query rows, and the heads of one group, into a block divides that
  traffic; the standard flash structure, predicted 4-6x on the kernel.

  🔴 **NOT TAKEN, AND HERE IS THE ARITHMETIC FOR WHY.** With `--batch` the sweep is 2.75 s; a 4x attention would make
  it about 1.8 s. That is a second, for a kernel rewrite with real bug risk on a port whose correctness took three
  bisections to establish. Revisit it when a sweep is thousands of proteins or the proteins are long, and measure
  before building: at 60-300 residues the weight file was always the bigger number.

Neither is a kernel-tuning problem. The arithmetic was never the cost: at 400 residues the whole forward is about
0.9 TFLOP, which this card does in milliseconds.

## 🔴 The port does not beat its reference, and a single run cannot tell you whether it does

It was reported here as beating the Python path - 0.834 against 0.808 on the 20 eval-test proteins - and that was
wrong in the way this repository's notes keep warning about: both sides were ONE run. Five seeds of this port give
0.804, 0.817, 0.822, 0.823, 0.834 (mean 0.820, sd 0.011); the reference in float32 is 0.812, inside that range. The
0.834 was the top of the spread.

What is real, measured by rerunning the reference in float32 rather than argued: **+0.004** from precision. Its
default bfloat16 quantises the log-probabilities into steps of 0.25 - `lp1` comes back as -4.3202, -3.3202, -3.0702 -
so pairs tie and the top L/5 orders them arbitrarily. Everything beyond that +0.004 was the realisation and noise:
the paired difference had sd 0.062 over 20 proteins and won 11 of them.

Compare a change against the same seed, and quote a mean over realisations or `--ensemble=8`.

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

## 🔴 The Python arm to compare against is `transformers`, NOT the default `vllm`

MarinFold's `InferenceConfig.backend` defaults to `"vllm"` and this port's speed table was written against
`transformers`, which looked like comparing against a fallback. Measured rather than assumed, it is the other way
round: for the PAIRWISE readout vLLM is **1.2 to 2.7x slower**, and the gap widens with length (136 vs 111 ms at 50
residues, 2555 vs 939 at 800). Cold it is 18.7 s against 5.8.

The reason is the shape of the work. Pairwise is one prefill and one batched step - two forward passes, no
generation - so vLLM's continuous batching and paged KV have nothing to amortise, while every call still pays engine
scheduling, IPC to a separate EngineCore process, and logprob extraction over the vocabulary. vLLM is built for many
concurrently generating sequences; this method has none.

🔴 **AND ROLLOUT CANNOT RUN ON A CURRENT vLLM AT ALL**: on 0.31.0 EngineCore raises on the first sampled request and
the engine dies. `pyproject.toml` pins only `vllm>=0.6`, so the default backend and the non-default method are an
untested combination upstream. Rollout measurements here are all `transformers` (14.4 s a protein at n=100).

🔴 **AND INSTALLING vLLM REWRITES THE ENVIRONMENT EVERY EARLIER NUMBER CAME FROM** - it pulled transformers 4.57 ->
5.17 (past marinfold's own `transformers<5` pin) and torch 2.7 -> 2.13, and the venv then needed isolating from the
system `dist-packages` and about fifteen packages reinstalling. Re-measured after: transformers is 111 ms at 50
residues against 113 before and 939 at 800 against 878, so the earlier figures stand. **Re-run the arm you are
comparing against after any environment change, rather than assuming it moved or that it did not.**
