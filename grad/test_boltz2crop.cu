// Boltz-2's training crop (boltz2crop.h) against Boltz's own (BoltzCropper.crop, the cp branch's) on the kitchen sink
// featurised for boltz2 - protein, a modified residue as one token, DNA, RNA, ligands of one and many atoms - with a
// synthetic truth: each chain a 3.8 A walk inside one sphere, so chains touch and interfaces abound, 8% of the tokens
// wholly unresolved and 5% of the other atoms. Writes the entry for boltz2_crop_oracle.py, which crops it with Boltz's
// own code under recorded random draws (and compares the interfaces this file finds with Boltz's compute_interfaces);
// --replay then crops with the same draws here and must keep the same tokens.
//
//   nvcc -O2 -std=c++17 -arch=sm_80 -o grad/test-boltz2crop grad/test_boltz2crop.cu -lcublas -lcublasLt -ldl -lcurand
//   cpp/featurise/af3-featurise <dir> --no-weights --family=boltz2 --job=fixtures/kitchen-sink-relabelled.json
//   grad/test-boltz2crop --input=<dir> --out=<case dir>
//   PYTHONPATH=<boltz cp checkout>/src ~/venv_boltz/bin/python grad/boltz2_crop_oracle.py <case dir> <boltz cp checkout>
//   grad/test-boltz2crop --replay=<case dir>
#include <fstream>
#include <random>
#include <sstream>
#include "../af3/src/common.cuh"
#include "of3loss.h"
#include "boltz2loss.h"
#include "boltz2crop.h"

static void put(const std::string& path, const std::vector<double>& v) {
  std::ofstream f(path, std::ios::binary); f.write((const char*)v.data(), v.size() * 8);
}
static std::vector<double> get(const std::string& path) {
  std::ifstream f(path, std::ios::binary); std::vector<double> v;
  f.seekg(0, std::ios::end); v.resize((size_t)f.tellg() / 8); f.seekg(0); f.read((char*)v.data(), v.size() * 8);
  if (!f) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
  return v;
}

static int replay(const std::string& dir) {
  const auto tk = get(dir + "/tokens.bin");
  b2crop::Entry E;
  for (size_t t = 0; t < tk.size() / 7; ++t) {
    const double* r = &tk[t * 7];
    E.tok.push_back({(int)r[0], (int)r[1], {r[2], r[3], r[4]}, r[5] > 0, (int)r[6]});
    if (std::find(E.chains.begin(), E.chains.end(), (int)r[0]) == E.chains.end()) E.chains.push_back((int)r[0]);
  }
  const auto fc = get(dir + "/ours_ifaces.bin");
  for (size_t k = 0; k < fc.size() / 2; ++k) E.ifaces.push_back({(int)fc[2 * k], (int)fc[2 * k + 1]});
  // trials.txt (the oracle's): `maxTokens maxAtoms chain ifaceA ifaceB | n v n v ... | kept tokens`
  std::ifstream f(dir + "/trials.txt");
  if (!f) { fprintf(stderr, "no %s/trials.txt: run boltz2_crop_oracle.py first\n", dir.c_str()); return 1; }
  std::string line; int trials = 0, same = 0; size_t sizes = 0;
  std::map<std::string, int> kinds;
  while (std::getline(f, line)) {
    std::stringstream ss(line); std::string a, b;
    std::getline(ss, a, '|'); std::getline(ss, b, '|'); std::string c; std::getline(ss, c);
    std::stringstream sa(a); int mt, ma, ch, i1, i2; sa >> mt >> ma >> ch >> i1 >> i2;
    std::vector<std::pair<int, int>> draws; { std::stringstream sb(b); int n, v; while (sb >> n >> v) draws.push_back({n, v}); }
    std::vector<int> theirs; { std::stringstream sc(c); int t; while (sc >> t) theirs.push_back(t); }
    size_t at = 0; bool diverged = false;
    auto draw = [&](int n) {
      if (at >= draws.size() || draws[at].first != n) { diverged = true; return 0; }
      return draws[at++].second;
    };
    std::vector<int> ours;
    try { ours = b2crop::crop(E, mt, ma, draw, ch, {i1, i2}); } catch (const std::exception&) { diverged = true; }
    const bool ok = !diverged && at == draws.size() && ours == theirs;
    if (!ok && trials - same < 5)
      printf("  trial %d (max %d tokens, %d atoms, chain %d, interface %d-%d): ours %zu tokens, Boltz's %zu%s\n", trials, mt, ma, ch, i1, i2,
             ours.size(), theirs.size(), diverged ? " (the draws diverged)" : "");
    ++trials; same += ok; sizes += theirs.size();
    ++kinds[ch >= 0 ? "chain" : i1 >= 0 ? "interface" : "drawn"];
  }
  printf("%d crops (%d of a sampled chain, %d of a sampled interface, %d drawn; %.0f tokens on average of %zu): %d the same "
         "tokens as Boltz's  %s\n", trials, kinds["chain"], kinds["interface"], kinds["drawn"], (double)sizes / std::max(1, trials),
         E.tok.size(), same, same == trials && trials > 0 ? "PASS" : "FAIL");
  return same == trials && trials > 0 ? 0 : 1;
}

int main(int argc, char** argv) {
  std::string input, out, rp;
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--input=", 8)) input = argv[i] + 8;
    else if (!strncmp(argv[i], "--out=", 6)) out = argv[i] + 6;
    else if (!strncmp(argv[i], "--replay=", 9)) rp = argv[i] + 9;
  }
  if (!rp.empty()) return replay(rp);
  if (input.empty() || out.empty()) { fprintf(stderr, "--input= and --out=, or --replay=\n"); return 1; }
  M.load(input);
  const int n = (int)M.meta("batch.tokens"), dense = (int)M.meta("batch.dense");
  const size_t A = (size_t)n * dense;
  const int *names = M.i("batch.refAtomNameChars"), *asym = M.i("batch.features.asymId"), *ri = M.i("batch.features.residueIndex");
  of3::Layout L = of3::makeLayout(n, dense, M.f("batch.predDenseAtomMask"), names, M.i("batch.isDna"), M.i("batch.isRna"),
                                  M.i("batch.isLigand"), M.i("batch.isModified"), asym, nullptr);
  b2::Layout B = b2::makeLayout(L, names, M.i("batch.aatype"), M.i("batch.isModified"));
  // the truth: each chain a walk from a random point inside a sphere holding them all (a step that leaves it redrawn)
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
      // (float32's rounding, as Boltz holds coordinates)
      for (int k = 0; k < 3; ++k) xt[i * 3 + k] = (double)(float)(c[k] + 1.2 * N(rng));
      gm[i] = !gone && U(rng) > 0.05;
    }
  }
  // (the chains numbered from 0 in order, as Boltz numbers its chains and their tokens' asym_id; the batch's from 1)
  std::vector<int> chainIdx(n); { std::map<int, int> at; for (int t = 0; t < n; ++t) { if (!at.count(asym[t])) { const int k = (int)at.size(); at[asym[t]] = k; } chainIdx[t] = at[asym[t]]; } }
  const b2crop::Entry E = b2crop::entry(n, dense, chainIdx.data(), ri, B.center, L.exists, xt, gm);
  if (system(("mkdir -p " + out).c_str()) != 0) return 1;
  std::vector<double> tk, at, fc;
  int resolved = 0;
  for (const auto& k : E.tok) { tk.insert(tk.end(), {(double)k.asym, (double)k.res, k.c[0], k.c[1], k.c[2], (double)k.resolved, (double)k.atoms}); resolved += k.resolved; }
  // every existing atom (chain, x, y, z, present) in token order - chains contiguous, as Boltz's atom table is
  for (int t = 0; t < n; ++t) for (int s = 0; s < dense; ++s) {
    const size_t i = (size_t)t * dense + s;
    if (L.exists[i]) at.insert(at.end(), {(double)chainIdx[t], xt[i * 3], xt[i * 3 + 1], xt[i * 3 + 2], gm[i]});
  }
  for (const auto& [a, b] : E.ifaces) fc.insert(fc.end(), {(double)a, (double)b});
  put(out + "/tokens.bin", tk); put(out + "/atoms.bin", at); put(out + "/ours_ifaces.bin", fc);
  printf("%d tokens (%d resolved) in %zu chains, %zu interfaces, %zu atoms\n", n, resolved, E.chains.size(), E.ifaces.size(), at.size() / 5);
  return 0;
}
