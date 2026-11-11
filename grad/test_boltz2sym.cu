// Boltz-2's symmetry correction (boltz2sym.h) on fixtures/boltz2sym/job.json - a homodimer with ASP, GLU, PHE and TYR,
// a DNA strand, two glycerols - with a synthetic truth and a prediction that has the two chains, the two glycerols, a
// glycerol's ends and some side chains' symmetric atoms swapped: writes the case and the truth it chose, for
// boltz2_sym_oracle.py, which calls Boltz-2's own minimum_lddt_symmetry_coords (and get_chain_symmetries for the
// chain swaps) on it. Two crops: everything, and without chain B (whose atoms chain A can still take).
//
//   nvcc -O2 -std=c++17 -arch=sm_80 -o grad/test-boltz2sym grad/test_boltz2sym.cu -lcublas -lcublasLt -ldl -lcurand
//   cpp/featurise/af3-featurise <dir> --no-weights --family=boltz2 --job=fixtures/boltz2sym/job.json
//   grad/test-boltz2sym --input=<dir> --out=<case dir>
//   ~/venv_boltz/bin/python grad/boltz2_sym_oracle.py <case dir>
#include <fstream>
#include <random>
#include "../af3/src/common.cuh"
#include "boltz2sym.h"

static void put(const std::string& path, const std::vector<double>& v) {
  std::ofstream f(path, std::ios::binary); f.write((const char*)v.data(), v.size() * 8);
}

int main(int argc, char** argv) {
  std::string input, out;
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--input=", 8)) input = argv[i] + 8;
    else if (!strncmp(argv[i], "--out=", 6)) out = argv[i] + 6;
  }
  if (input.empty() || out.empty()) { fprintf(stderr, "--input= and --out= are required\n"); return 1; }
  M.load(input);
  const int n = (int)M.meta("batch.tokens"), D = (int)M.meta("batch.dense");
  const int *names = M.i("batch.refAtomNameChars"), *asym = M.i("batch.features.asymId"), *ent = M.i("batch.features.entityId"),
            *ri = M.i("batch.features.residueIndex"), *aat = M.i("batch.aatype"), *dna = M.i("batch.isDna"),
            *lig = M.i("batch.isLigand"), *mod = M.i("batch.isModified");
  const float* exists = M.f("batch.predDenseAtomMask");
  of3::PermInput P; P.n = n; P.dense = D;
  P.ent.assign(ent, ent + n); P.asym.assign(asym, asym + n); P.ri.assign(ri, ri + n);
  P.name.assign((size_t)n * D, "");
  for (size_t i = 0; i < (size_t)n * D; ++i) {
    if (!(exists[i] > 0)) continue;
    std::string nm; for (int c = 0; c < 4; ++c) { int ch = names[i * 4 + c]; if (ch > 0) nm += (char)(ch + 32); }
    P.name[i] = nm;
  }
  // the truth: a 3.8 A walk of tokens, each token's atoms about it; 3% of the protein atoms unresolved
  std::mt19937_64 rng(11); std::normal_distribution<double> N(0, 1); std::uniform_real_distribution<double> U(0, 1);
  P.xt.assign((size_t)n * D * 3, 0); P.gm.assign((size_t)n * D, 0);
  double c[3] = {0, 0, 0};
  for (int t = 0; t < n; ++t) {
    double s[3] = {N(rng), N(rng), N(rng)}, sn = sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
    for (int p = 0; p < 3; ++p) c[p] += 3.8 * s[p] / sn;
    for (int k = 0; k < D; ++k) {
      const size_t i = (size_t)t * D + k;
      if (P.name[i].empty()) continue;
      for (int p = 0; p < 3; ++p) P.xt[i * 3 + p] = c[p] + 1.2 * N(rng);
      P.gm[i] = lig[t] ? 1 : U(rng) > 0.03;
    }
  }
  // the glycerols' alternatives (perms.txt's form: the identity's names, then each permutation's)
  for (int t = 0; t < n; ++t)
    if (lig[t]) P.perms[{asym[t], ri[t]}] = {{"C1", "O1", "C2", "O2", "C3", "O3"}, {"C3", "O3", "C2", "O2", "C1", "O1"}};
  // the chains' first tokens, by asym
  std::map<int, int> firstOf; for (int t = n - 1; t >= 0; --t) firstOf[asym[t]] = t;
  auto slotOf = [&](int t, const char* nm) { for (int k = 0; k < D; ++k) if (P.name[(size_t)t * D + k] == nm) return (size_t)t * D + k; return (size_t)-1; };
  for (int crop = 0; crop < 2; ++crop) {
    std::vector<int> keep;
    for (int t = 0; t < n; ++t) if (crop == 0 || asym[t] != asym[16]) keep.push_back(t);   // (crop 1: without chain B)
    const int m = (int)keep.size();
    // the prediction: each crop atom at its swap partner's truth, then noise (0.3 A). Chain A (asym of token 0) at
    // chain B's place, B at A's; glycerol D at E's and E at D's, each with its ends swapped; ASP OD1/OD2 of the first
    // copy, PHE's ring of the second, the DNA's second phosphate's OP1/OP2
    const int aA = asym[0], aB = asym[16];
    std::vector<double> xp((size_t)m * D * 3, 0);
    for (int k = 0; k < m; ++k) {
      const int t = keep[k];
      int ts = t;
      if (asym[t] == aA) ts = t + 16; else if (asym[t] == aB) ts = t - 16;
      else if (lig[t]) { const int g0 = firstOf[asym[t]]; const int other = asym[t] == asym[38] ? 44 : 38; ts = other + (t - g0); }
      for (int s = 0; s < D; ++s) {
        const size_t i = (size_t)t * D + s;
        if (P.name[i].empty()) continue;
        std::string nm = P.name[i];
        if (lig[t]) { if (nm == "C1") nm = "C3"; else if (nm == "C3") nm = "C1"; else if (nm == "O1") nm = "O3"; else if (nm == "O3") nm = "O1"; }
        if (t == 2 && (nm == "OD1" || nm == "OD2")) nm = nm == "OD1" ? "OD2" : "OD1";               // ASP of chain A
        if (t == 16 + 4) { if (nm == "CD1") nm = "CD2"; else if (nm == "CD2") nm = "CD1"; else if (nm == "CE1") nm = "CE2"; else if (nm == "CE2") nm = "CE1"; }
        if (t == 33 && (nm == "OP1" || nm == "OP2")) nm = nm == "OP1" ? "OP2" : "OP1";               // the DNA's second
        size_t si = slotOf(ts, nm.c_str());
        if (lig[t]) {   // (one atom a token: the other glycerol's token carrying the name)
          const int other = asym[t] == asym[38] ? 44 : 38;
          for (int q = other; q < other + 6 && si == (size_t)-1; ++q) si = slotOf(q, nm.c_str());
        }
        if (si == (size_t)-1) { fprintf(stderr, "no %s on token %d\n", nm.c_str(), ts); return 1; }
        for (int p = 0; p < 3; ++p) xp[((size_t)k * D + s) * 3 + p] = P.xt[si * 3 + p] + 0.3 * N(rng);
      }
    }
    std::vector<std::string> standard(m);
    for (int k = 0; k < m; ++k) standard[k] = b2::standardName(aat[keep[k]], dna[keep[k]] > 0, lig[keep[k]] > 0, mod[keep[k]] > 0);
    std::mt19937_64 gen(1);
    std::vector<double> xt, gm;
    const auto R = b2::symmetryTruth(P, keep, xp, standard, gen, xt, gm);
    printf("crop %d (%d tokens): %d chain combinations, chose %d (lDDT %.4f), %d atom swaps\n", crop, m, R.combos, R.chosen, R.lddt, R.atomSwaps);
    // the case for this crop
    const std::string dir = out + "/crop" + std::to_string(crop);
    if (system(("mkdir -p " + dir).c_str()) != 0) return 1;
    std::vector<double> kp(keep.begin(), keep.end()), st(m);
    for (int k = 0; k < m; ++k) st[k] = (double)aat[keep[k]];
    put(dir + "/keep.bin", kp); put(dir + "/xp.bin", xp); put(dir + "/ours_xt.bin", xt); put(dir + "/ours_gm.bin", gm);
    { std::ofstream f(dir + "/standard.txt"); for (auto& s : standard) f << (s.empty() ? "-" : s) << "\n"; }
  }
  // the entry, shared by both crops
  std::vector<double> tok((size_t)n * 5), ex((size_t)n * D);
  for (int t = 0; t < n; ++t) { tok[t * 5] = asym[t]; tok[t * 5 + 1] = ent[t]; tok[t * 5 + 2] = ri[t]; tok[t * 5 + 3] = lig[t]; tok[t * 5 + 4] = dna[t]; }
  { std::ofstream f(out + "/names.txt"); for (auto& s : P.name) f << (s.empty() ? "-" : s) << "\n"; }
  { std::ofstream f(out + "/perms.txt"); for (auto& [k, v] : P.perms) { f << k.first << " " << k.second; for (auto& nm : v) { f << " |"; for (auto& a : nm) f << " " << a; } f << "\n"; } }
  put(out + "/tok.bin", tok); put(out + "/xt.bin", P.xt); put(out + "/gm.bin", P.gm);
  put(out + "/dims.bin", {(double)n, (double)D});
  return 0;
}
