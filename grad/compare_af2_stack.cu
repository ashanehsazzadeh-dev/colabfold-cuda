// AlphaFold 2's main Evoformer stack against JAX on one input (grad/compare_af2_stack_jax.py's dump): the native
// stack in float32 and BF16, weights frozen and DETERMINISTIC, every arm's outputs and input gradients against JAX's
// float64 - beside JAX's own float32 and BF16 against the same - and the time of a forward and backward each way.
//
//   grad/compare-af2-stack <dump dir> [--reps=5]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include "af2.cuh"
using namespace grad;

struct Dump {
  std::map<std::string, std::vector<float>> t;
  explicit Dump(const std::string& dir) {
    std::ifstream idx(dir + "/model.idx"), bin(dir + "/model.bin", std::ios::binary);
    if (!idx || !bin) { fprintf(stderr, "cannot read %s\n", dir.c_str()); exit(1); }
    std::string line;
    while (std::getline(idx, line)) {
      std::istringstream ls(line);
      std::string kind, name; ls >> kind >> name;
      if (kind == "m") continue;
      size_t off, len; ls >> off >> len;
      std::vector<float> v(len);
      bin.seekg((std::streamoff)off * 4);
      bin.read((char*)v.data(), (std::streamsize)len * 4);
      t[name] = std::move(v);
    }
  }
  const std::vector<float>& at(const std::string& k) const {
    auto it = t.find(k);
    if (it == t.end()) { fprintf(stderr, "missing %s\n", k.c_str()); exit(1); }
    return it->second;
  }
};
static real* upload(const std::vector<float>& h) {
  real* d; GK(cudaMalloc(&d, h.size() * sizeof(real)));
  GK(cudaMemcpy(d, h.data(), h.size() * sizeof(real), cudaMemcpyHostToDevice));
  return d;
}
static std::vector<float> hostv(const real* d, size_t n) {
  std::vector<float> h(n); GK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost)); return h;
}
static double rel(const std::vector<float>& a, const std::vector<float>& b) {
  double e = 0, y = 0;
  for (size_t i = 0; i < a.size(); ++i) { e += (double)(a[i] - b[i]) * (a[i] - b[i]); y += (double)b[i] * b[i]; }
  return sqrt(e / (y + 1e-300));
}
static double cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double ab = 0, aa = 0, bb = 0;
  for (size_t i = 0; i < a.size(); ++i) { ab += (double)a[i] * b[i]; aa += (double)a[i] * a[i]; bb += (double)b[i] * b[i]; }
  return ab / sqrt(aa * bb + 1e-300);
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: compare-af2-stack <dump dir> [--reps=5]\n"); return 2; }
  int reps = 5;
  for (int i = 2; i < argc; ++i) if (!strncmp(argv[i], "--reps=", 7)) reps = atoi(argv[i] + 7);
  init();
  Dump d(argv[1]);
  const int L = (int)d.at("meta/L")[0], S = (int)d.at("meta/S")[0], nb = (int)d.at("meta/nblocks")[0];
  af2::Stack st; st.blocks.resize(nb);
  for (int k = 0; k < nb; ++k) {
    af2::Block& b = st.blocks[k];
    b.extra = false; b.opmFirst = d.at("meta/opm_first")[0] > 0.5f; b.Cm = 256; b.Cz = 128;
    af2::forEachParam(b, [&](const std::string& n, Param& p, size_t len) {
      allocParamFrozen(p, "b" + std::to_string(k) + "/" + n, len); b.params.add(p);
      const auto& v = d.at("p/" + p.name);
      if (v.size() != len) { fprintf(stderr, "%s: %zu in the dump, %zu expected\n", p.name.c_str(), v.size(), len); exit(1); }
      GK(cudaMemcpy(p.w, v.data(), len * 4, cudaMemcpyHostToDevice));
    });
  }
  const size_t mr = (size_t)S * L * 256, pr = (size_t)L * L * 128;
  real *msa = upload(d.at("in/msa")), *pair = upload(d.at("in/pair"));
  real *mm = upload(d.at("in/msa_mask")), *pm = upload(d.at("in/pair_mask"));
  real *ctm = upload(d.at("ct/msa")), *ctp = upload(d.at("ct/pair"));
  real *dm, *dp; GK(cudaMalloc(&dm, mr * 4)); GK(cudaMalloc(&dp, pr * 4));
  const char* K[4] = {"out/msa", "out/pair", "g/msa", "g/pair"};
  std::vector<std::vector<float>> ref, j32, jbf;
  for (auto* k : K) { ref.push_back(d.at(k)); j32.push_back(d.at(std::string("jax32/") + k)); jbf.push_back(d.at(std::string("jaxbf/") + k)); }
  printf("AF2 main stack, %d blocks, L %d, S %d (multimer v3 weights), frozen; outputs and input gradients against JAX float64\n", nb, L, S);
  printf("  %-26s %12s %12s %12s %12s   %s\n", "", "msa out", "pair out", "d msa", "d pair", "cosine (d msa, d pair)");
  auto row = [&](const char* name, const std::vector<std::vector<float>>& g, const std::vector<std::vector<float>>& r) {
    printf("  %-26s %12.2e %12.2e %12.2e %12.2e   %.7f %.7f\n", name, rel(g[0], r[0]), rel(g[1], r[1]), rel(g[2], r[2]),
           rel(g[3], r[3]), cosine(g[2], r[2]), cosine(g[3], r[3]));
  };
  row("JAX float32 (highest)", j32, ref);
  row("JAX BF16", jbf, ref);
  setDeterministic(true);
  double ms[2];
  std::vector<std::vector<float>> got[2];
  for (int bf = 0; bf < 2; ++bf) {
    setBf16(bf);
    std::vector<double> t;
    for (int r = 0; r < reps + 1; ++r) {
      ARENA.reset();
      GK(cudaStreamSynchronize(STREAM));
      auto t0 = std::chrono::steady_clock::now();
      st.forward(msa, pair, mm, pm, S, L);
      GK(cudaMemcpyAsync(dm, ctm, mr * 4, cudaMemcpyDeviceToDevice, STREAM));
      GK(cudaMemcpyAsync(dp, ctp, pr * 4, cudaMemcpyDeviceToDevice, STREAM));
      st.backward(mm, pm, dm, dp);
      GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
      if (r) t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(t.begin(), t.end()); ms[bf] = t[t.size() / 2];
    got[bf] = {hostv(st.msaIn.back(), mr), hostv(st.pairIn.back(), pr), hostv(dm, mr), hostv(dp, pr)};
    row(bf ? "native BF16" : "native float32", got[bf], ref);
  }
  printf("  and against each other (the comparison a BF16 run against another BF16 run makes):\n");
  row("native BF16 vs JAX BF16", got[1], jbf);
  row("JAX BF16 vs JAX float32", jbf, j32);
  printf("forward + backward (input gradients), median of %d: native float32 %.1f ms, BF16 %.1f ms; JAX float32 %.1f ms, "
         "BF16 %.1f ms\n", reps, ms[0], ms[1], d.at("time/jax32_ms")[0], d.at("time/jaxbf_ms")[0]);
  return 0;
}
