// A DESIGN STEP's cost through grad/'s AlphaFold 2: the whole model (embedder, extra-MSA stack, main stack, single,
// structure module, heads) forward with saves and backward into the inputs, the weights FROZEN - what a binder-design
// loop (bindcraft2) runs every step, against which grad/ is being made fast. Each stage timed on its own (a sync after
// it), forward and backward, so it lines up with the inference port's profile (cf-af2 --profile) at the same input.
//
//   af2-featurise in --bundle=<model-multimer> --sequence=<A>:<B>      (one MSA row: a designed sequence)
//   grad/bench-af2-design in --bundle=<model-multimer> [--bf16] [--reps=5]
//
//   nvcc -O2 -std=c++17 -arch=sm_80 --default-stream per-thread -o grad/bench-af2-design grad/bench_af2_design.cu \
//        -lcublas -lcublasLt -ldl -lcurand
// Random cotangents on the structure module's trajectory, the pLDDT and the distogram stand in for a design loss
// (a loss is a few kernels; the gradient's cost is everything behind it).
#include "cli.h"
#include "../af2/src/evoformer.cuh"
#include "../cpp/featurise/af2_weights.h"
#include "af2.cuh"
#include "af2io.cuh"
#include "af2sm.cuh"
#include <chrono>

namespace g = grad;

static g::real* devReal(const std::vector<double>& h) {
  std::vector<g::real> r(h.begin(), h.end());
  g::real* d; GK(cudaMalloc(&d, std::max<size_t>(r.size(), 1) * sizeof(g::real)));
  GK(cudaMemcpy(d, r.data(), r.size() * sizeof(g::real), cudaMemcpyHostToDevice));
  return d;
}
static g::real* devReal(const float* dev, size_t n) {
  std::vector<float> h(n); GK(cudaMemcpy(h.data(), dev, n * 4, cudaMemcpyDeviceToHost));
  return devReal(std::vector<double>(h.begin(), h.end()));
}
static std::vector<double> gauss(size_t n, unsigned seed, double sd) {
  std::vector<double> v(n); unsigned s = seed * 2654435761u + 1;
  for (auto& x : v) { s = s * 1664525u + 1013904223u; double u1 = (s >> 8) / 16777216.0 + 1e-9; s = s * 1664525u + 1013904223u;
    double u2 = (s >> 8) / 16777216.0; x = sd * std::sqrt(-2 * std::log(u1)) * std::cos(6.283185307 * u2); }
  return v;
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: bench-af2-design <input dir> --bundle=<dir> [--bf16] [--reps=N]\n"); return 1; }
  std::string input = argv[1], bundle;
  int reps = 5; bool freeze = true;
  for (int i = 2; i < argc; ++i) {
    if (!strncmp(argv[i], "--bundle=", 9)) bundle = argv[i] + 9;
    else if (!strcmp(argv[i], "--bf16")) g::BF16 = true;
    else if (!strcmp(argv[i], "--no-freeze")) freeze = false;   // (weight gradients computed too: the training cost)
    else if (auto v = g::cli::value(argv[i], "--reps")) reps = g::cli::count(argv[i], v);
    else g::cli::unknown(argv[i]);
  }
  if (bundle.empty()) { fprintf(stderr, "--bundle=<dir> (an AF2 bundle: af2-featurise's)\n"); return 1; }
  GK(cudaStreamCreateWithFlags(&STREAM, cudaStreamNonBlocking));   // (the stacks' CUDA graphs need a capturable one)
  CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
  g::STREAM = STREAM;
  g::init();
  M.loadBundle(bundle, "", [&](const std::map<std::string, std::vector<long long>>& shapes) {
    lf::Json manifest = lf::parseJson(lf::weights::readText(bundle + "/manifest.json"));
    lf::weights::Shapes S; S.shape = shapes;
    return lf::weights::af2WeightLines(manifest, S, "");
  });
  M.load(input);
  const bool multimer = M.flag("meta/multimer");
  const int L = (int)M.len("aatype"), N = (int)(M.len("f0/msa_mask") / L);
  const int E = (int)(M.len("f0/extra_msa_mask") / L);
  const size_t pairs = (size_t)L * L;
  g::Params ps;
  auto load = [&](const std::string& nm, g::Param& p, size_t len, int block) {
    g::allocParam(p, nm + (block >= 0 ? "@" + std::to_string(block) : std::string()), len); ps.add(p);
    const size_t have = M.len("w/" + nm) / (block >= 0 ? (size_t)dimW(nm, 0) : 1);
    if (have != len) { fprintf(stderr, "%s: %zu, %zu expected\n", nm.c_str(), have, len); exit(1); }
    std::vector<float> h(len); GK(cudaMemcpy(h.data(), P(nm, block), len * 4, cudaMemcpyDeviceToHost));
    std::vector<g::real> r(h.begin(), h.end());
    GK(cudaMemcpy(p.w, r.data(), len * sizeof(g::real), cudaMemcpyHostToDevice));
  };
  auto plain = [&](const std::string& nm, g::Param& p, size_t len) { load(nm, p, len, -1); };
  g::af2::Embedder emb; emb.multimer = multimer;
  g::af2::forEachParam(emb, plain);
  const int nExtra = (int)dimW("evoformer/extra_msa_stack/outer_product_mean/left_projection/weights", 0);
  const int nMain = (int)dimW("evoformer/evoformer_iteration/outer_product_mean/left_projection/weights", 0);
  g::af2::Stack ext, mainS;
  ext.blocks.resize(nExtra); mainS.blocks.resize(nMain);
  for (int k = 0; k < nExtra; ++k) {
    g::af2::Block& b = ext.blocks[k]; b.extra = true; b.Cm = emb.Ce; b.opmFirst = multimer;
    g::af2::forEachParam(b, [&](const std::string& nm, g::Param& p, size_t len) { load("evoformer/extra_msa_stack/" + nm, p, len, k); });
  }
  for (int k = 0; k < nMain; ++k) {
    g::af2::Block& b = mainS.blocks[k]; b.opmFirst = multimer;
    g::af2::forEachParam(b, [&](const std::string& nm, g::Param& p, size_t len) { load("evoformer/evoformer_iteration/" + nm, p, len, k); });
  }
  g::af2::StructureModule sm;
  g::af2::forEachParam(sm, plain);
  g::af2::Heads hd; hd.hasPae = M.has("w/predicted_aligned_error_head/logits/weights");
  // (the published multimer bundle carries no distogram head - the page never needed it; a design loss does, so the
  // loop will read DeepMind's parameters. For the timing a missing head takes random weights of its shape, and says so)
  std::vector<std::string> randomised;
  g::af2::forEachParam(hd, [&](const std::string& nm, g::Param& p, size_t len) {
    if (M.has("w/" + nm)) { plain(nm, p, len); return; }
    g::allocParam(p, nm, len); ps.add(p); randomised.push_back(nm);
    auto r = gauss(len, (unsigned)len, 0.02); std::vector<g::real> h(r.begin(), r.end());
    GK(cudaMemcpy(p.w, h.data(), len * sizeof(g::real), cudaMemcpyHostToDevice));
  });
  for (auto& nm : randomised) printf("  (not in the bundle, random for timing: %s)\n", nm.c_str());
  if (freeze) g::freezeParams(ps);                      // design: the weights are constants
  g::af2::EmbedInputs in{};
  in.L = L; in.N = N; in.E = E;
  in.msaFeat = devReal(W("f0/msa_feat"), M.len("f0/msa_feat")); in.aatype = Idev("aatype");
  in.ri = Idev("residue_index"); in.asym = Idev("asym_id"); in.entity = Idev("entity_id"); in.sym = Idev("sym_id");
  in.extraMsa = Idev("f0/extra_msa"); in.hasDel = devReal(W("f0/extra_has_deletion"), (size_t)E * L);
  in.delVal = devReal(W("f0/extra_deletion_value"), (size_t)E * L);
  in.prevRow = devReal(std::vector<double>((size_t)L * emb.C, 0)); in.prevPair = devReal(std::vector<double>(pairs * emb.Cz, 0));
  in.prevPos = devReal(std::vector<double>((size_t)L * 111, 0));
  g::real *msaMask = devReal(W("f0/msa_mask"), (size_t)N * L), *extraMask = devReal(W("f0/extra_msa_mask"), (size_t)E * L);
  g::real* seqMask = devReal(W("seq_mask"), L);
  std::vector<double> pmH(pairs); { auto sq = std::vector<float>(M.f("seq_mask"), M.f("seq_mask") + L);
    for (int i = 0; i < L; ++i) for (int j = 0; j < L; ++j) pmH[(size_t)i * L + j] = sq[i] * sq[j]; }
  g::real* pairMask = devReal(pmH);
  g::af2::ResidueTables T;
  T.defaultFrames = devReal(W("c/rigid_group_default_frame"), M.len("c/rigid_group_default_frame"));
  T.litPos = devReal(W("c/atom14_rigid_group_positions"), M.len("c/atom14_rigid_group_positions"));
  T.atom14Mask = devReal(W("c/atom14_mask"), M.len("c/atom14_mask"));
  T.atom37Mask = devReal(W("c/atom37_mask"), M.len("c/atom37_mask"));
  T.atom14Group = Idev("c/atom14_to_rigid_group"); T.atom37To14 = Idev("c/atom37_to_atom14");
  T.aatype = Idev("aatype");
  printf("design step (%s, %s): %d residues, %d MSA rows, %d extra rows; extra stack %d blocks, main %d, structure module "
         "%d iterations, %s, %s, weights frozen\n", bundle.c_str(), input.c_str(), L, N, E, nExtra, nMain, sm.iterations,
         multimer ? "multimer" : "monomer", g::BF16 ? "bf16" : "float32");
  g::real *msa, *pair, *extra;
  GK(cudaMalloc(&msa, (size_t)N * L * emb.C * sizeof(g::real))); GK(cudaMalloc(&pair, pairs * emb.Cz * sizeof(g::real)));
  GK(cudaMalloc(&extra, (size_t)E * L * emb.Ce * sizeof(g::real)));
  auto ctD = devReal(gauss(pairs * hd.dgBins, 3, 1)), ctP = devReal(gauss((size_t)L * hd.plddtBins, 4, 1)),
       ctT = devReal(gauss((size_t)sm.iterations * L * 12, 5, 1));
  // each stage timed with a sync after it: the stages' sum is a little over the step (no overlap across them)
  const char* names[] = {"embedder", "extra stack", "main stack", "single + structure module", "heads"};
  std::vector<std::vector<double>> fw(5), bw(5);
  const bool trace = getenv("BENCH_TRACE") != nullptr;   // (prints each stage as it ends: which one a fault is in)
  auto now = [&](const char* after = "") { GK(cudaStreamSynchronize(STREAM)); if (trace && *after) fprintf(stderr, "  ok: %s\n", after); return std::chrono::steady_clock::now(); };
  auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
  for (int rep = 0; rep < reps + 1; ++rep) {
    g::ARENA.reset();
    auto t0 = now();
    g::af2::EmbedSave es = g::af2::embedForward(emb, in, msa, pair, extra);
    auto t1 = now("embed fwd");
    ext.forward(extra, pair, extraMask, pairMask, E, L);
    auto t2 = now("extra fwd");
    mainS.forward(msa, ext.pairIn.back(), msaMask, pairMask, N, L);
    auto t3 = now("main fwd");
    const g::real *m = mainS.msaIn.back(), *z = mainS.pairIn.back();
    g::real* single = g::ARENA.get((size_t)L * hd.Cs); hd.single.forward(m, single, L);
    g::af2::SmRun sr; g::af2::smForward(sm, sr, single, z, seqMask, T, L);
    auto t4 = now("sm fwd");
    g::af2::HeadOut ho; g::af2::HeadSave hs = g::af2::headsForward(hd, m, z, sr.acts[sm.iterations], L, N, ho);
    auto t5 = now("heads fwd");
    g::real *dm = g::ARENA.zeros((size_t)N * L * emb.C), *dz = g::ARENA.zeros(pairs * emb.Cz), *dact = g::ARENA.zeros((size_t)L * sm.C),
            *dsg = g::ARENA.zeros((size_t)L * hd.Cs);
    g::af2::HeadOut d{}; d.distogram = ctD; d.plddt = ctP;
    g::af2::headsBackward(hd, hs, m, z, sr.acts[sm.iterations], L, N, d, nullptr, dm, dz, dact);
    auto b5 = now("heads bwd");
    g::af2::smBackward(sm, sr, seqMask, T, ctT, dact, nullptr, nullptr, nullptr, nullptr, nullptr, dsg, dz);
    hd.single.backward(m, dsg, dm, L, true);
    auto b4 = now("sm bwd");
    mainS.backward(msaMask, pairMask, dm, dz);
    auto b3 = now("main bwd");
    g::real* de = g::ARENA.zeros((size_t)E * L * emb.Ce);
    ext.backward(extraMask, pairMask, de, dz);
    auto b2 = now("extra bwd");
    g::af2::embedBackward(emb, in, es, dm, dz, de);
    auto b1 = now("embed bwd");
    if (!rep) continue;                                  // (the first: kernels loaded, graphs captured, keep granted)
    double f[5] = {ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4), ms(t4, t5)};
    double b[5] = {ms(b2, b1), ms(b3, b2), ms(b4, b3), ms(b5, b4), ms(t5, b5)};
    for (int s = 0; s < 5; ++s) { fw[s].push_back(f[s]); bw[s].push_back(b[s]); }
  }
  auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
  double tf = 0, tb = 0;
  printf("  %-28s %10s %10s\n", ("median of " + std::to_string(reps)).c_str(), "forward", "backward");
  for (int s = 0; s < 5; ++s) {
    printf("  %-28s %8.1f ms %8.1f ms\n", names[s], med(fw[s]), med(bw[s]));
    tf += med(fw[s]); tb += med(bw[s]);
  }
  printf("  %-28s %8.1f ms %8.1f ms   step %.1f ms; main stack kept %zu of %d blocks\n", "total", tf, tb, tf + tb,
         mainS.keptBlocks(), nMain);
  return 0;
}
