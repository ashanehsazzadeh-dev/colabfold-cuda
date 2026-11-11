// Boltz-2's pocket / contact conditioning for training, two halves:
//   1. the sampler (boltz2contact.h) against Boltz's own process_token_features (the cp branch's) on the kitchen sink
//      featurised for boltz2 with a synthetic truth (test_boltz2crop.cu's: each chain a 3.8 A walk in one sphere, 8% of
//      the tokens unresolved, 5% of the other atoms) - hundreds of sub-entries and option sets under the oracle's
//      recorded random draws, which must give the same class and threshold on every pair;
//   2. the module (boltz2contact.cuh): its forward against Boltz's own ContactConditioning on the checkpoint's weights
//      (to float64's rounding under -DGRAD_F64, float32's otherwise), and its backward by central differences.
//
//   nvcc -O2 -std=c++17 -arch=sm_80 -o grad/test-boltz2contact grad/test_boltz2contact.cu -lcublas -lcublasLt -ldl -lcurand -lcuda
//   nvcc -O2 -std=c++17 -arch=sm_80 -DGRAD_F64 -o grad/test-boltz2contact-f64 grad/test_boltz2contact.cu -lcublas -lcublasLt -ldl -lcurand -lcuda
//   cpp/featurise/af3-featurise <dir> --no-weights --family=boltz2 --job=fixtures/kitchen-sink-relabelled.json
//   grad/test-boltz2contact --input=<dir> --out=<case dir>
//   PYTHONPATH=<boltz cp checkout>/src ~/venv_boltz/bin/python grad/boltz2_contact_oracle.py <case dir> [<boltz2_conf.ckpt>]
//   grad/test-boltz2contact --replay=<case dir>       (and grad/test-boltz2contact-f64 --replay=<case dir>)
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include "../af3/src/common.cuh"
#include "of3loss.h"
#include "boltz2loss.h"
#include "boltz2contact.cuh"
#include "gradcheck.cuh"

static void put(const std::string& path, const std::vector<double>& v) {
  std::ofstream f(path, std::ios::binary); f.write((const char*)v.data(), v.size() * 8);
}
template <class T = double> static std::vector<T> get(const std::string& path) {
  std::ifstream f(path, std::ios::binary); std::vector<T> v;
  if (!f) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
  f.seekg(0, std::ios::end); v.resize((size_t)f.tellg() / sizeof(T)); f.seekg(0); f.read((char*)v.data(), v.size() * sizeof(T));
  return v;
}

static int replaySampler(const std::string& dir) {
  const auto tk = get(dir + "/tokens.bin"), at = get(dir + "/atoms.bin");
  std::vector<b2contact::Token> E;
  size_t a = 0;
  for (size_t t = 0; t < tk.size() / 5; ++t) {
    const double* r = &tk[t * 5];
    b2contact::Token k{(int)r[0], (int)r[1], (int)r[2], r[3] > 0, {}};
    for (int s = 0; s < (int)r[4]; ++s, ++a)
      if (at[a * 4 + 3] > 0) k.atoms.push_back({(float)at[a * 4], (float)at[a * 4 + 1], (float)at[a * 4 + 2]});
    E.push_back(k);
  }
  // trials.txt: `pocketProp contactProp geometricP onlyLigand onlyPP | count tokens... | draws | base i j cls thr ... (or R)`
  std::ifstream f(dir + "/trials.txt");
  if (!f) { fprintf(stderr, "no %s/trials.txt: run boltz2_contact_oracle.py first\n", dir.c_str()); return 1; }
  std::string line; int trials = 0, same = 0, raised = 0, conditioned = 0;
  while (std::getline(f, line)) {
    std::stringstream ss(line); std::string sa, sb, sc, sd;
    std::getline(ss, sa, '|'); std::getline(ss, sb, '|'); std::getline(ss, sc, '|'); std::getline(ss, sd);
    b2contact::Options o; int lig, pp;
    { std::stringstream s(sa); s >> o.pocketProp >> o.contactProp >> o.geometricP >> lig >> pp; o.onlyLigandBinderPocket = lig; o.onlyPPContact = pp; }
    std::vector<b2contact::Token> T;
    { std::stringstream s(sb); int c, t; s >> c; while (s >> t) T.push_back(E[t]); }
    // the draws, replayed in order: a draw of another kind or size than Boltz made is a divergence
    struct Draw { char kind; std::vector<double> v; };
    std::vector<Draw> draws;
    { std::stringstream s(sc); std::string tag;
      while (s >> tag) {
        Draw d{tag[0], {}}; double x;
        const int k = tag[0] == 'U' ? 1 : tag[0] == 'P' || tag[0] == 'G' ? 2 : -1;
        if (k > 0) for (int i = 0; i < k; ++i) { s >> x; d.v.push_back(x); }
        else { double n, kk; s >> n >> kk; d.v = {n, kk}; for (int i = 0; i < (int)kk; ++i) { s >> x; d.v.push_back(x); } }
        draws.push_back(d);
      } }
    size_t at2 = 0; bool diverged = false;
    auto next = [&](char kind) -> const Draw* {
      if (at2 >= draws.size() || draws[at2].kind != kind) { diverged = true; return nullptr; }
      return &draws[at2++];
    };
    b2contact::Rng r;
    r.random = [&] { const Draw* d = next('U'); return d && !diverged ? d->v[0] : 1.0; };   // (1 ends every loop once diverged)
    r.pick = [&](int n) { const Draw* d = next('P'); if (d && (int)d->v[0] != n) diverged = true; return d && !diverged ? (int)d->v[1] : 0; };
    r.geometric = [&](double p) { const Draw* d = next('G'); if (d && d->v[0] != p) diverged = true; return d ? (long)d->v[1] : 1L; };
    r.sample = [&](int n, int k) {
      const Draw* d = next('S'); std::vector<int> o2;
      if (!d || (int)d->v[0] != n || (int)d->v[1] != k) { diverged = true; return std::vector<int>(k, 0); }
      for (int i = 0; i < k; ++i) o2.push_back((int)d->v[2 + i]);
      return o2;
    };
    const int n = (int)T.size();
    bool ok;
    std::string trimmed = sd; trimmed.erase(0, trimmed.find_first_not_of(' '));
    try {
      const b2contact::Conditioning C = b2contact::sample(T, o, r);
      if (trimmed[0] == 'R') ok = false;
      else {
        std::stringstream s(trimmed); int base; s >> base;
        std::vector<int> cls((size_t)n * n, base); std::vector<float> thr((size_t)n * n, 0.f);
        int i, j, c; double t;
        while (s >> i >> j >> c >> t) { cls[(size_t)i * n + j] = c; thr[(size_t)i * n + j] = (float)t; }
        ok = cls == C.cls && thr == C.thr;
        conditioned += C.conditioned();
      }
    } catch (const std::exception&) { ok = trimmed[0] == 'R'; ++raised; }
    ok = ok && !diverged && at2 == draws.size();
    if (!ok && trials - same < 5)
      printf("  trial %d (%d tokens, pocket %.2f contact %.2f geometric %.1f%s%s): %s\n", trials, n, o.pocketProp, o.contactProp,
             o.geometricP, lig ? " ligand-only binder" : "", pp ? " protein-protein only" : "", diverged ? "the draws diverged" : "differs");
    ++trials; same += ok;
  }
  printf("sampler: %d samples (%d conditioned, %d raised where Boltz raises): %d the same classes and thresholds as Boltz's  %s\n",
         trials, conditioned, raised, same, same == trials && trials > 0 ? "PASS" : "FAIL");
  return same == trials && trials > 0 ? 0 : 1;
}

static grad::real* devReal(const std::vector<double>& h) {
  std::vector<grad::real> r(h.begin(), h.end());
  grad::real* d; GK(cudaMalloc(&d, std::max<size_t>(r.size(), 1) * sizeof(grad::real)));
  GK(cudaMemcpy(d, r.data(), r.size() * sizeof(grad::real), cudaMemcpyHostToDevice));
  return d;
}
static std::vector<double> hostD(const grad::real* d, size_t n) {
  std::vector<grad::real> h(n); GK(cudaMemcpy(h.data(), d, n * sizeof(grad::real), cudaMemcpyDeviceToHost));
  return std::vector<double>(h.begin(), h.end());
}

static int replayModule(const std::string& dir) {
  namespace g = grad;
  g::STREAM = STREAM; g::init();
  g::ContactConditioning m;
  g::alloc(m, "contact_conditioning.");
  const auto w = get<float>(dir + "/weights.bin");
  size_t off = 0;
  g::forEachParam(m, "contact_conditioning.", [&](const std::string&, g::Param& p, size_t n, bool) {
    std::vector<g::real> r(w.begin() + off, w.begin() + off + n); off += n;
    GK(cudaMemcpy(p.w, r.data(), n * sizeof(g::real), cudaMemcpyHostToDevice));
  });
  if (off != w.size()) { fprintf(stderr, "weights.bin: %zu values, %zu expected\n", w.size(), off); return 1; }
  const bool f64 = sizeof(g::real) == 8;
  const double bar = f64 ? 1e-13 : 1e-5;
  std::ifstream f(dir + "/modules.txt");
  int n, trial, k = 0, failed = 0;
  g::ContactInput in;
  b2contact::Conditioning keep; int bestM = -1;
  while (f >> n >> trial) {
    const auto x = get(dir + "/module" + std::to_string(k) + "_in.bin");
    const auto ref = get(dir + "/module" + std::to_string(k) + (f64 ? "_f64.bin" : "_f32.bin"));
    const size_t nn = (size_t)n * n;
    b2contact::Conditioning c; c.n = n;
    for (size_t p = 0; p < nn; ++p) { c.cls.push_back((int)x[p]); c.thr.push_back((float)x[nn + p]); }
    in.upload(c);
    g::real* pair = devReal(std::vector<double>(nn * m.C, 0.0));
    g::contactForward(m, in, pair);
    const auto y = hostD(pair, nn * m.C);
    double e2 = 0, r2 = 0, worst = 0;
    for (size_t i = 0; i < y.size(); ++i) { const double d = y[i] - ref[i]; e2 += d * d; r2 += ref[i] * ref[i]; worst = std::max(worst, std::fabs(d)); }
    const double rel = std::sqrt(e2 / std::max(r2, 1e-300));
    printf("module case %d (%d tokens, %d encoded pairs%s): relRMS %.2e, worst |d| %.2e against Boltz's ContactConditioning (%s)  %s\n",
           k, n, in.m, trial == -1 ? ", padded" : trial == -2 ? ", all unspecified" : "", rel, worst, f64 ? "float64" : "float32",
           rel <= bar ? "PASS" : "FAIL");
    failed += !(rel <= bar);
    GK(cudaFree(pair));
    if (trial >= 0 && in.m > bestM) { keep = c; bestM = in.m; }   // (the sampled case with the most encoded pairs)
    ++k;
  }
  if (!k) { fprintf(stderr, "no %s/modules.txt\n", dir.c_str()); return 1; }
  // the backward, on the sampled case with the most encoded pairs and again with three padded tokens and its first five tokens' pairs UNSPECIFIED
  // (a mix Boltz never makes, so every parameter has a gradient): dpair a random cotangent
  for (int pass = 0; pass < 2; ++pass) {
    b2contact::Conditioning c = keep;
    if (pass == 1) {   // three padded tokens at the end (class -1, threshold 0)
      const int n0 = c.n, n1 = n0 + 3; c.n = n1;
      c.cls.assign((size_t)n1 * n1, -1); c.thr.assign((size_t)n1 * n1, 0.f);
      for (int i = 0; i < n0; ++i) for (int j = 0; j < n0; ++j) { c.cls[(size_t)i * n1 + j] = keep.cls[(size_t)i * n0 + j]; c.thr[(size_t)i * n1 + j] = keep.thr[(size_t)i * n0 + j]; }
      for (int i = 0; i < 5; ++i) for (int j = 0; j < n0; ++j) c.cls[(size_t)i * n1 + j] = b2contact::UNSPECIFIED;
    }
    in.upload(c);
    const size_t nn = (size_t)c.n * c.n, P = nn * m.C;
    std::mt19937_64 rng(11 + pass); std::normal_distribution<double> N(0, 1);
    std::vector<double> cth(P); for (auto& v : cth) v = N(rng);
    g::real* ct = devReal(cth);
    g::real* pair; GK(cudaMalloc(&pair, P * sizeof(g::real)));
    for (g::Param* p : {&m.unspecified, &m.unselected, &m.W, &m.b}) GK(cudaMemset(p->g, 0, p->n * sizeof(g::real)));
    g::contactBackward(m, in, ct);
    g::GradCheck gc;
    gc.add(m.unspecified); gc.add(m.unselected); gc.add(m.W); gc.add(m.b);
    gc.output(pair, ct, P);
    printf("gradcheck (%d tokens, %d encoded pairs%s):\n", c.n, in.m, pass ? ", 3 padded, 5 rows unspecified" : "");
    failed += gc.run([&] { GK(cudaMemsetAsync(pair, 0, P * sizeof(g::real), g::STREAM)); g::contactForward(m, in, pair); });
    GK(cudaFree(ct)); GK(cudaFree(pair));
  }
  printf("module: %s\n", failed ? "FAIL" : "PASS");
  return failed ? 1 : 0;
}

int main(int argc, char** argv) {
  std::string input, out, rp;
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--input=", 8)) input = argv[i] + 8;
    else if (!strncmp(argv[i], "--out=", 6)) out = argv[i] + 6;
    else if (!strncmp(argv[i], "--replay=", 9)) rp = argv[i] + 9;
  }
  if (!rp.empty()) { const int a = replaySampler(rp); const int b = replayModule(rp); return a || b; }
  if (input.empty() || out.empty()) { fprintf(stderr, "--input= and --out=, or --replay=\n"); return 1; }
  M.load(input);
  const int n = (int)M.meta("batch.tokens"), dense = (int)M.meta("batch.dense");
  const size_t A = (size_t)n * dense;
  const int *names = M.i("batch.refAtomNameChars"), *asym = M.i("batch.features.asymId"), *ri = M.i("batch.features.residueIndex");
  const int *isDna = M.i("batch.isDna"), *isRna = M.i("batch.isRna"), *isLig = M.i("batch.isLigand");
  of3::Layout L = of3::makeLayout(n, dense, M.f("batch.predDenseAtomMask"), names, isDna, isRna, isLig, M.i("batch.isModified"), asym, nullptr);
  b2::Layout B = b2::makeLayout(L, names, M.i("batch.aatype"), M.i("batch.isModified"));
  // the truth (test_boltz2crop.cu's): each chain a walk from a random point inside a sphere holding them all
  std::mt19937_64 rng(5); std::normal_distribution<double> N(0, 1); std::uniform_real_distribution<double> U(0, 1);
  const double R = 3.8 * std::cbrt((double)n) * 0.9;
  std::vector<double> xt(A * 3, 0), gm(A, 0);
  double c[3] = {0, 0, 0};
  auto inside = [&](const double* p) { return p[0] * p[0] + p[1] * p[1] + p[2] * p[2] < R * R; };
  for (int t = 0; t < n; ++t) {
    if (t == 0 || asym[t] != asym[t - 1]) { do { for (double& v : c) v = R * (2 * U(rng) - 1); } while (!inside(c)); }
    else {
      double p[3];
      do { double s[3] = {N(rng), N(rng), N(rng)}, sn = std::sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
           for (int k = 0; k < 3; ++k) p[k] = c[k] + 3.8 * s[k] / sn; } while (!inside(p));
      for (int k = 0; k < 3; ++k) c[k] = p[k];
    }
    const bool gone = U(rng) < 0.08;
    for (int s = 0; s < dense; ++s) {
      const size_t i = (size_t)t * dense + s;
      if (!L.exists[i]) continue;
      for (int k = 0; k < 3; ++k) xt[i * 3 + k] = (double)(float)(c[k] + 1.2 * N(rng));
      gm[i] = !gone && U(rng) > 0.05;
    }
  }
  // chains numbered from 0 in order (Boltz's asym_id); molecule type from the batch's flags (const.chain_type_ids)
  std::vector<int> chainIdx(n), mol(n);
  { std::map<int, int> m; for (int t = 0; t < n; ++t) { if (!m.count(asym[t])) { const int k = (int)m.size(); m[asym[t]] = k; } chainIdx[t] = m[asym[t]]; } }
  for (int t = 0; t < n; ++t) mol[t] = isLig[t] ? b2contact::NONPOLYMER : isDna[t] ? b2contact::DNA : isRna[t] ? b2contact::RNA : b2contact::PROTEIN;
  const auto T = b2contact::tokens(n, dense, chainIdx.data(), ri, mol.data(), B.center, L.exists, xt, gm);
  if (system(("mkdir -p " + out).c_str()) != 0) return 1;
  std::vector<double> tk, at;
  int resolved = 0, ligand = 0;
  for (int t = 0; t < n; ++t) {
    int atoms = 0;
    for (int s = 0; s < dense; ++s) {
      const size_t i = (size_t)t * dense + s;
      if (!L.exists[i]) continue;
      ++atoms; at.insert(at.end(), {xt[i * 3], xt[i * 3 + 1], xt[i * 3 + 2], gm[i]});
    }
    tk.insert(tk.end(), {(double)chainIdx[t], (double)ri[t], (double)mol[t], (double)T[t].resolved, (double)atoms});
    resolved += T[t].resolved; ligand += mol[t] == b2contact::NONPOLYMER;
  }
  put(out + "/tokens.bin", tk); put(out + "/atoms.bin", at);
  printf("%d tokens (%d resolved, %d ligand) in %d chains, %zu atoms\n", n, resolved, ligand, chainIdx[n - 1] + 1, at.size() / 4);
  return 0;
}
