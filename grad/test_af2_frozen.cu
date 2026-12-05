// FROZEN WEIGHTS and DETERMINISTIC on AlphaFold 2's main Evoformer stack (af2::Stack), float32 and BF16:
//   - DETERMINISTIC: two runs' outputs and input gradients bitwise equal (dQ and the bias gradients in fixed point,
//     cuBLASLt's algorithm not timed), where the default's float atomics differ in the last bits
//   - frozen weights (freezeParams: no parameter gradients): the input gradients bitwise those of the full backward
//     under DETERMINISTIC - the weight-gradient work skipped, nothing else changed
//   - the default mode within its own run-to-run difference of DETERMINISTIC's
// and the backward's time with and without parameter gradients, at a design-loop shape.
//   grad/test-af2-frozen [--L=256 --S=128 --blocks=8]   (the timing shape)
#include <cstring>
#include <chrono>
#include <algorithm>
#include <curand.h>
#include "af2.cuh"
#include "af3.cuh"
using namespace grad;

static curandGenerator_t gen;
static float* randn(size_t n, float sd) {
  float* p; GK(cudaMalloc(&p, ((n + 1) & ~1) * 4)); curandGenerateNormal(gen, p, (n + 1) & ~1, 0.f, sd); return p;
}
static std::vector<float> hostv(const float* d, size_t n) {
  std::vector<float> h(n); GK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost)); return h;
}
static float* mask(size_t rows, size_t cols, unsigned seed) {   // ~1 in 9 zero, a whole row and column zero
  std::vector<float> h(rows * cols);
  for (size_t i = 0; i < h.size(); ++i) h[i] = ((i * 2654435761u + seed) % 9) && i / cols != 1 && i % cols != 2 ? 1.f : 0.f;
  float* p; GK(cudaMalloc(&p, h.size() * 4)); GK(cudaMemcpy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); return p;
}
static double rel(const std::vector<float>& a, const std::vector<float>& b) {
  double e = 0, y = 0;
  for (size_t i = 0; i < a.size(); ++i) { e += (double)(a[i] - b[i]) * (a[i] - b[i]); y += (double)b[i] * b[i]; }
  return sqrt(e / (y + 1e-30));
}
static size_t differing(const std::vector<float>& a, const std::vector<float>& b) {
  size_t n = 0;
  for (size_t i = 0; i < a.size(); ++i) n += memcmp(&a[i], &b[i], 4) != 0;
  return n;
}
static int fails = 0;
static void check(const char* what, bool ok, const char* detail) {
  printf("  %-66s %s%s\n", what, detail, ok ? "" : "  <-- FAIL");
  fails += !ok;
}
static int opt(int argc, char** argv, const char* name, int def) {
  const size_t n = strlen(name);
  for (int i = 1; i < argc; ++i) if (!strncmp(argv[i], name, n) && argv[i][n] == '=') return atoi(argv[i] + n + 1);
  return def;
}

struct Case {
  af2::Stack st;
  int S, L, nb;
  size_t mr, pr;
  float *msa, *pair, *ctm, *ctp, *mm, *pm, *dm, *dp;
  Case(int S_, int L_, int nb_, unsigned seed) : S(S_), L(L_), nb(nb_) {
    curandSetPseudoRandomGeneratorSeed(gen, seed); curandSetGeneratorOffset(gen, 0);   // (the same weights every Case of a seed)
    st.blocks.resize(nb);
    for (auto& b : st.blocks)
      af2::forEachParam(b, [&](const std::string& n, Param& p, size_t len) {
        p.name = n; p.n = len; p.w = randn(len, 0.05f); GK(cudaMalloc(&p.g, len * 4)); b.params.add(p); });
    mr = (size_t)S * L * 256; pr = (size_t)L * L * 128;
    msa = randn(mr, 1.f); pair = randn(pr, 1.f); ctm = randn(mr, 1.f); ctp = randn(pr, 1.f);
    mm = mask(S, L, 1); pm = mask(L, L, 5);
    GK(cudaMalloc(&dm, mr * 4)); GK(cudaMalloc(&dp, pr * 4));
  }
  // forward and backward; the outputs and the input gradients
  std::vector<std::vector<float>> run() {
    for (auto& b : st.blocks) b.params.zeroGrad();
    ARENA.reset();
    st.forward(msa, pair, mm, pm, S, L);
    GK(cudaMemcpyAsync(dm, ctm, mr * 4, cudaMemcpyDeviceToDevice, STREAM));
    GK(cudaMemcpyAsync(dp, ctp, pr * 4, cudaMemcpyDeviceToDevice, STREAM));
    st.backward(mm, pm, dm, dp);
    GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
    return {hostv(st.msaIn.back(), mr), hostv(st.pairIn.back(), pr), hostv(dm, mr), hostv(dp, pr)};
  }
  // a forward alone, the ordinary one or forwardOnly (a stopped recycle's): median ms of reps, and the keep arena's
  // high-water mark (what the ordinary forward holds for a backward)
  double forwardMs(int reps, bool only, size_t* keepHigh = nullptr) {
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) {
      ARENA.reset();
      GK(cudaStreamSynchronize(STREAM));
      auto t0 = std::chrono::steady_clock::now();
      if (only) st.forwardOnly(msa, pair, mm, pm, S, L); else st.forward(msa, pair, mm, pm, S, L);
      GK(cudaStreamSynchronize(STREAM));
      t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    if (keepHigh) *keepHigh = st.keep.high;
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
  }
  double backwardMs(int reps) {   // the backward alone, median of reps
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) {
      for (auto& b : st.blocks) b.params.zeroGrad();
      ARENA.reset();
      st.forward(msa, pair, mm, pm, S, L);
      GK(cudaMemcpyAsync(dm, ctm, mr * 4, cudaMemcpyDeviceToDevice, STREAM));
      GK(cudaMemcpyAsync(dp, ctp, pr * 4, cudaMemcpyDeviceToDevice, STREAM));
      GK(cudaStreamSynchronize(STREAM));
      auto t0 = std::chrono::steady_clock::now();
      st.backward(mm, pm, dm, dp);
      GK(cudaStreamSynchronize(STREAM));
      t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
  }
  void freeze() { for (auto& b : st.blocks) freezeParams(b.params); }
  std::vector<float> paramGrads() {   // every parameter's gradient, concatenated
    std::vector<float> all;
    for (auto& b : st.blocks) for (auto* p : b.params.all) { auto h = hostv(p->g, p->n); all.insert(all.end(), h.begin(), h.end()); }
    return all;
  }
};

static const char* NAMES[4] = {"msa out", "pair out", "d msa (input gradient)", "d pair (input gradient)"};

int main(int argc, char** argv) {
  init();
  curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
  // (--cold-capture: the CUDA-graph arm alone, its first call captured cold)
  const bool coldOnly = std::any_of(argv + 1, argv + argc, [](const char* x) { return !strcmp(x, "--cold-capture"); });
  if (coldOnly) ARENA.growable();   // (the arena mapping its memory as it grows, as the training programs run it)
  std::vector<std::vector<float>> ref;   // (float32 DETERMINISTIC: what BF16 is held to - the same weights and inputs)
  for (int bf = 0; bf < 2 && !coldOnly; ++bf) {
    setBf16(bf);
    printf("AF2 main stack, 3 blocks, L 48, S 32, %s\n", bf ? "BF16" : "float32");
    Case c(32, 48, 3, 11);
    setDeterministic(false);
    auto a1 = c.run(), a2 = c.run();
    setDeterministic(true);
    char buf[160];
    auto d1 = c.run(); auto pg1 = c.paramGrads();
    auto d2 = c.run(); auto pg2 = c.paramGrads();
    {
      const size_t m = differing(pg1, pg2);
      snprintf(buf, sizeof buf, "%zu of %zu differ", m, pg1.size());
      check("DETERMINISTIC run to run, every parameter gradient", m == 0, buf);
    }
    double selfDefault = 0;
    for (int k = 0; k < 4; ++k) selfDefault = std::max(selfDefault, rel(a1[k], a2[k]));
    snprintf(buf, sizeof buf, "default, run to run: worst %.2e", selfDefault);
    check("(the float atomics' run-to-run difference)", true, buf);
    for (int k = 0; k < 4; ++k) {
      size_t n = differing(d1[k], d2[k]);
      snprintf(buf, sizeof buf, "%zu of %zu differ", n, d1[k].size());
      char what[120]; snprintf(what, sizeof what, "DETERMINISTIC run to run, %s", NAMES[k]);
      check(what, n == 0, buf);
    }
    if (!bf) {   // float32: the two modes differ only in the order of float sums
      double vsDefault = 0;
      for (int k = 0; k < 4; ++k) vsDefault = std::max(vsDefault, rel(d1[k], a1[k]));
      snprintf(buf, sizeof buf, "%.2e (bar 4x run to run + 1e-6)", vsDefault);
      check("DETERMINISTIC against the default", vsDefault <= 4 * selfDefault + 1e-6, buf);
      ref = d1;
    } else {     // BF16: each mode rounds its own way (an exact dQ sum, cuBLASLt's heuristic algorithm, not the timed
                 // one) - held as no further from float32 than the default is
      double eD = 0, eA = 0;
      for (int k = 0; k < 4; ++k) { eD = std::max(eD, rel(d1[k], ref[k])); eA = std::max(eA, rel(a1[k], ref[k])); }
      snprintf(buf, sizeof buf, "%.2e, the default %.2e (bar 1.25x the default's)", eD, eA);
      check("DETERMINISTIC against float32, as the default is", eD <= 1.25 * eA, buf);
    }
    {   // forwardOnly: the same output, nothing kept
      ARENA.reset(); c.st.forward(c.msa, c.pair, c.mm, c.pm, c.S, c.L); GK(cudaStreamSynchronize(STREAM));
      auto m0 = hostv(c.st.msaIn.back(), c.mr), p0 = hostv(c.st.pairIn.back(), c.pr);
      ARENA.reset(); c.st.forwardOnly(c.msa, c.pair, c.mm, c.pm, c.S, c.L); GK(cudaStreamSynchronize(STREAM));
      const size_t n = differing(hostv(c.st.msaIn.back(), c.mr), m0) + differing(hostv(c.st.pairIn.back(), c.pr), p0);
      snprintf(buf, sizeof buf, "%zu differ, %zu blocks kept", n, c.st.keptBlocks());
      check("forwardOnly against forward (DETERMINISTIC), msa and pair out", n == 0 && c.st.keptBlocks() == 0, buf);
    }
    c.freeze();
    auto f1 = c.run();
    for (int k = 0; k < 4; ++k) {
      size_t n = differing(f1[k], d1[k]);
      snprintf(buf, sizeof buf, "%zu of %zu differ", n, d1[k].size());
      char what[120]; snprintf(what, sizeof what, "frozen against full (DETERMINISTIC), %s", NAMES[k]);
      check(what, n == 0, buf);
    }
    setDeterministic(false);
  }
  // the AF3 lineage's pairformer block (af3.cuh): the same three checks - DETERMINISTIC to the bit, frozen weights'
  // input gradients bitwise the full backward's
  for (int bf = 0; bf < 2 && !coldOnly; ++bf) {
    setBf16(bf);
    printf("AF3 pairformer block, n 80, %s\n", bf ? "BF16" : "float32");
    curandSetPseudoRandomGeneratorSeed(gen, 4); curandSetGeneratorOffset(gen, 0);
    const int n = 80, Cz = 128, Cs = 384, Hp = 4, Dp = 32, Hs = 16, Ds = 24;
    af3::Pairformer b; af3::Dialect d; Params ps;
    af3::forEachParam(b, "blk", Cz, Cs, Hp, Dp, Hs, Ds, 4, 4, false, true, [&](const std::string& nm, Param& p, size_t len) {
      p.name = nm; p.n = len; p.w = randn(len, 0.05f); GK(cudaMalloc(&p.g, len * 4)); ps.add(p); });
    for (auto* p : ps.all)
      if (p->name.find("Scale") != std::string::npos) { std::vector<float> one(p->n, 1.f); GK(cudaMemcpy(p->w, one.data(), p->n * 4, cudaMemcpyHostToDevice)); }
    const size_t nn = (size_t)n * n;
    float *pair = randn(nn * Cz, 1.f), *sing = randn((size_t)n * Cs, 1.f), *ctp = randn(nn * Cz, 1.f), *cts = randn((size_t)n * Cs, 1.f);
    float *pm = mask(n, n, 7), *seq = mask(1, n, 9);
    float *po, *so, *dp, *ds;
    GK(cudaMalloc(&po, nn * Cz * 4)); GK(cudaMalloc(&so, (size_t)n * Cs * 4)); GK(cudaMalloc(&dp, nn * Cz * 4)); GK(cudaMalloc(&ds, (size_t)n * Cs * 4));
    auto run = [&]() {
      ps.zeroGrad(); ARENA.reset();
      auto sv = af3::pairformerForward(b, d, pair, sing, pm, pm, seq, nullptr, po, so, n);
      af3::pairformerBackward(b, d, sv, pm, pm, seq, ctp, cts, dp, ds, nullptr);
      GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
      return std::vector<std::vector<float>>{hostv(po, nn * Cz), hostv(so, (size_t)n * Cs), hostv(dp, nn * Cz), hostv(ds, (size_t)n * Cs)};
    };
    const char* nm[4] = {"pair out", "single out", "d pair (input gradient)", "d single (input gradient)"};
    char buf[160], what[120];
    setDeterministic(false);
    auto a1 = run(), a2 = run();
    double self = 0; for (int k = 0; k < 4; ++k) self = std::max(self, rel(a1[k], a2[k]));
    snprintf(buf, sizeof buf, "default, run to run: worst %.2e", self);
    check("(the float atomics' run-to-run difference)", true, buf);
    setDeterministic(true);
    auto pgs = [&]() { std::vector<float> all; for (auto* p : ps.all) { auto h = hostv(p->g, p->n); all.insert(all.end(), h.begin(), h.end()); } return all; };
    auto d1 = run(); auto pg1 = pgs();
    auto d2 = run(); auto pg2 = pgs();
    {
      const size_t m = differing(pg1, pg2);
      snprintf(buf, sizeof buf, "%zu of %zu differ", m, pg1.size());
      check("DETERMINISTIC run to run, every parameter gradient", m == 0, buf);
    }
    for (int k = 0; k < 4; ++k) {
      const size_t m = differing(d1[k], d2[k]);
      snprintf(buf, sizeof buf, "%zu of %zu differ", m, d1[k].size()); snprintf(what, sizeof what, "DETERMINISTIC run to run, %s", nm[k]);
      check(what, m == 0, buf);
    }
    freezeParams(ps);
    auto f1 = run();
    for (int k = 0; k < 4; ++k) {
      const size_t m = differing(f1[k], d1[k]);
      snprintf(buf, sizeof buf, "%zu of %zu differ", m, d1[k].size()); snprintf(what, sizeof what, "frozen against full (DETERMINISTIC), %s", nm[k]);
      check(what, m == 0, buf);
    }
    setDeterministic(false);
  }
  // THE WHOLE CALL AS A CUDA GRAPH (what an XLA FFI custom call marked command-buffer compatible gets): on a stream of
  // its own, DETERMINISTIC, the stack's forward and backward captured once - parameter gradients zeroed, forward,
  // cotangents loaded, backward - then replayed twice; each replay's outputs and input gradients bitwise a launched run's
  for (int bf = 0; bf < 2; ++bf) {
    setBf16(bf);
    setDeterministic(true);
    printf("AF2 main stack as one CUDA graph, 3 blocks, L 48, S 32, %s\n", bf ? "BF16" : "float32");
    cudaStream_t own; GK(cudaStreamCreateWithFlags(&own, cudaStreamNonBlocking));
    STREAM = own; GB(cublasSetStream(BLAS, STREAM));
    Case c(32, 48, 3, 11);
    // (--cold-capture, a fresh process: the first call captured, its one-off work - a GEMM plan, an arena chunk -
    // inside the capture; otherwise a launched call first does it uncaptured)
    const bool cold = std::any_of(argv + 1, argv + argc, [](const char* x) { return !strcmp(x, "--cold-capture"); });
    std::vector<std::vector<float>> launched;
    if (!cold) launched = c.run();
    else c.st.prepare(c.S, c.L);   // (the stack's buffers: all a cold capture needs first)
    auto call = [&]() {
      for (auto& b : c.st.blocks) b.params.zeroGrad();
      ARENA.reset();
      c.st.forward(c.msa, c.pair, c.mm, c.pm, c.S, c.L);
      GK(cudaMemcpyAsync(c.dm, c.ctm, c.mr * 4, cudaMemcpyDeviceToDevice, STREAM));
      GK(cudaMemcpyAsync(c.dp, c.ctp, c.pr * 4, cudaMemcpyDeviceToDevice, STREAM));
      c.st.backward(c.mm, c.pm, c.dm, c.dp);
    };
    cudaGraph_t g; cudaGraphExec_t ge;
    GK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
    call();
    GK(cudaStreamEndCapture(STREAM, &g));
    GK(cudaGraphInstantiate(&ge, g, 0));
    if (cold) launched = c.run();
    char buf[160], what[120];
    for (int rep = 0; rep < 2; ++rep) {
      GK(cudaMemsetAsync(c.dm, 0, c.mr * 4, STREAM)); GK(cudaMemsetAsync(c.dp, 0, c.pr * 4, STREAM));
      GK(cudaGraphLaunch(ge, STREAM));
      GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
      std::vector<std::vector<float>> got = {hostv(c.st.msaIn.back(), c.mr), hostv(c.st.pairIn.back(), c.pr), hostv(c.dm, c.mr), hostv(c.dp, c.pr)};
      for (int k = 0; k < 4; ++k) {
        const size_t m = differing(got[k], launched[k]);
        snprintf(buf, sizeof buf, "%zu of %zu differ", m, got[k].size());
        snprintf(what, sizeof what, "replay %d against launched, %s", rep + 1, NAMES[k]);
        check(what, m == 0, buf);
      }
    }
    GK(cudaGraphExecDestroy(ge)); GK(cudaGraphDestroy(g));
    GK(cudaStreamSynchronize(STREAM));
    STREAM = 0; GB(cublasSetStream(BLAS, STREAM));
    GK(cudaStreamDestroy(own));
    setDeterministic(false);
  }
  // timing at a design-loop shape: the backward with every parameter gradient, then frozen
  const int L = opt(argc, argv, "--L", 256), S = opt(argc, argv, "--S", 128), nb = opt(argc, argv, "--blocks", 8);
  for (int bf = 0; bf < 2 && !coldOnly; ++bf) {
    setBf16(bf);
    Case c(S, L, nb, 3);
    c.backwardMs(2);
    size_t kh = 0;
    const double fwd = c.forwardMs(5, false, &kh), fwdOnly = c.forwardMs(5, true);
    printf("%s forward, %d blocks, L %d, S %d: %.1f ms keeping %.0f MiB for a backward, forwardOnly %.1f ms keeping none\n",
           bf ? "BF16" : "float32", nb, L, S, fwd, kh / 1048576.0, fwdOnly);
    const double full = c.backwardMs(5);
    setDeterministic(true);
    const double det = c.backwardMs(5);
    setDeterministic(false);
    c.freeze();
    const double frozen = c.backwardMs(5);
    setDeterministic(true);
    const double frozenDet = c.backwardMs(5);
    setDeterministic(false);
    printf("%s backward, %d blocks, L %d, S %d: every parameter gradient %.1f ms (DETERMINISTIC %.1f), frozen %.1f ms "
           "(DETERMINISTIC %.1f) - %.2fx\n", bf ? "BF16" : "float32", nb, L, S, full, det, frozen, frozenDet, full / frozen);
  }
  printf(fails ? "FAIL\n" : "PASS\n");
  return fails != 0;
}
