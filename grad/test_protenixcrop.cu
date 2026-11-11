// Protenix's training crop (protenixcrop.h) against Protenix's own (CropData.get_crop_indices, protenix/utils/cropping.py)
// on the kitchen sink featurised for protenix2 - protein, modified residues as atoms, DNA, RNA, ligands of one and many
// atoms, a metal ion among them - with a synthetic truth: each chain a 3.8 A walk inside one sphere, 8% of the tokens
// wholly unresolved. Writes the tokens for protenix_crop_oracle.py, which crops them with Protenix's own code under
// recorded draws; --replay then crops with the same draws here and must keep the same tokens.
//
//   nvcc -O2 -std=c++17 -arch=sm_80 -o grad/test-protenixcrop grad/test_protenixcrop.cu -lcublas -lcublasLt -ldl -lcurand
//   cpp/featurise/af3-featurise <dir> --no-weights --family=protenix2 --job=fixtures/kitchen-sink-relabelled.json
//   grad/test-protenixcrop --input=<dir> --out=<case dir>
//   PYTHONPATH=<Protenix checkout> ~/venv_protenix/bin/python grad/protenix_crop_oracle.py <case dir>
//   grad/test-protenixcrop --replay=<case dir>
#include <fstream>
#include <random>
#include <sstream>
#include "../af3/src/common.cuh"
#include "of3loss.h"
#include "protenixcrop.h"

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
  std::vector<pxcrop::Token> tok;
  for (size_t t = 0; t < tk.size() / 7; ++t) {
    const double* r = &tk[t * 7];
    tok.push_back({(int)r[0], {(float)r[1], (float)r[2], (float)r[3]}, r[4] > 0, (int)r[5], (int)r[6]});
  }
  // trials.txt (the oracle's): `cropSize refChain[,refChain] | kind args... ; ... | method | kept tokens`
  std::ifstream f(dir + "/trials.txt");
  if (!f) { fprintf(stderr, "no %s/trials.txt: run protenix_crop_oracle.py first\n", dir.c_str()); return 1; }
  std::string line; int trials = 0, same = 0; std::map<std::string, int> kinds, hits; size_t sizes = 0;
  while (std::getline(f, line)) {
    std::vector<std::string> part; { std::stringstream ss(line); std::string p; while (std::getline(ss, p, '|')) part.push_back(p); }
    std::stringstream sa(part[0]); int cs; std::string rc; sa >> cs >> rc;
    std::vector<int> ref; { std::stringstream sr(rc); std::string x; while (std::getline(sr, x, ',')) ref.push_back(atoi(x.c_str())); }
    struct Rec { char kind; std::vector<long> v; };
    std::vector<Rec> rec;
    { std::stringstream sd(part[1]); std::string one;
      while (std::getline(sd, one, ';')) { std::stringstream so(one); char k; if (!(so >> k)) continue; Rec r{k, {}}; long x; while (so >> x) r.v.push_back(x); rec.push_back(r); } }
    std::string theirMethod; { std::stringstream sm(part[2]); sm >> theirMethod; }
    std::vector<int> theirs; { std::stringstream sk(part[3]); int t; while (sk >> t) theirs.push_back(t); }
    size_t at = 0; bool diverged = false;
    auto next = [&](char k) -> const Rec* { if (at >= rec.size() || rec[at].kind != k) { diverged = true; return nullptr; } return &rec[at++]; };
    pxcrop::Draws D;
    D.choice = [&](const std::vector<double>&) { auto r = next('c'); return r ? (int)r->v[0] : 0; };
    D.randint = [&](int lo, int hi) { auto r = next('i'); if (!r || r->v[0] != lo || r->v[1] != hi) { diverged = true; return lo; } return (int)r->v[2]; };
    D.randperm = [&](int m) { auto r = next('p'); std::vector<int> p; if (r && (int)r->v.size() == m) for (long x : r->v) p.push_back((int)x); else { diverged = true; for (int i = 0; i < m; ++i) p.push_back(i); } return p; };
    pxcrop::Crop C;
    try { C = pxcrop::crop(tok, cs, ref, D); } catch (const std::exception&) { diverged = true; }
    const bool ok = !diverged && at == rec.size() && C.keep == theirs && C.method == theirMethod;
    if (!ok && trials - same < 5)
      printf("  trial %d (%s, crop %d, reference chains %s): ours %zu tokens, Protenix's %zu%s\n", trials, theirMethod.c_str(), cs, rc.c_str(),
             C.keep.size(), theirs.size(), diverged ? " (the draws diverged)" : "");
    ++trials; same += ok; sizes += theirs.size(); ++kinds[theirMethod]; hits[theirMethod] += ok;
  }
  printf("%d crops (", trials);
  for (auto& [k, c] : kinds) printf("%s %d/%d ", k.c_str(), hits[k], c);
  printf("the same; %.0f tokens on average of %zu): %d the same tokens as Protenix's  %s\n", (double)sizes / std::max(1, trials), tok.size(),
         same, same == trials && trials > 0 ? "PASS" : "FAIL");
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
  const int *names = M.i("batch.refAtomNameChars"), *asym = M.i("batch.features.asymId");
  of3::Layout L = of3::makeLayout(n, dense, M.f("batch.predDenseAtomMask"), names, M.i("batch.isDna"), M.i("batch.isRna"),
                                  M.i("batch.isLigand"), M.i("batch.isModified"), asym, nullptr);
  std::vector<int> centre(n); for (int t = 0; t < n; ++t) centre[t] = L.atomized[t] ? L.start[t] : L.lddtRep[t];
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
      for (int k = 0; k < 3; ++k) xt[i * 3 + k] = c[k] + 1.2 * N(rng);
      gm[i] = !gone && U(rng) > 0.05;
    }
  }
  const auto tok = pxcrop::tokens(n, dense, asym, centre, L.exists, M.i("batch.refSpaceUid"), xt, gm);
  if (system(("mkdir -p " + out).c_str()) != 0) return 1;
  std::vector<double> tk; int resolved = 0, chains = 0, metals = 0;
  std::map<int, int> perChain, perUid; for (const auto& k : tok) { ++perChain[k.chain]; ++perUid[k.uid]; }
  for (const auto& k : tok) {
    tk.insert(tk.end(), {(double)k.chain, k.c[0], k.c[1], k.c[2], (double)k.resolved, (double)k.uid, (double)k.atoms});
    resolved += k.resolved; chains = std::max(chains, k.chain + 1); metals += perChain[k.chain] == 1 && perUid[k.uid] == 1 && k.atoms == 1;
  }
  put(out + "/tokens.bin", tk);
  printf("%d tokens (%d resolved) in %d chains, %d metal ions\n", n, resolved, chains, metals);
  return 0;
}
