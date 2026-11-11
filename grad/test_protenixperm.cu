// Protenix's truth permutation (protenixperm.h) on fixtures/protenixperm/job.json - a homodimer with ASP, GLU, PHE, TYR
// and LEU, a DNA strand, two glycerols - with a synthetic truth and predictions moved by a rigid motion: some with the
// two chains, the two glycerols, a glycerol's ends and side chains' symmetric atoms swapped, some only noise (where
// Protenix's identity, its revert and its fallback are reached). Writes each case and the truth it chose, for
// protenix_perm_oracle.py, which calls Protenix's own chain_permutation.run and atom_permutation.run on it, the
// random anchor replayed. Crops: everything, without chain B (contiguous: B is still a candidate; spatial: it is not),
// and parts of both chains.
//
//   nvcc -O2 -std=c++17 -arch=sm_80 -o grad/test-protenixperm grad/test_protenixperm.cu -lcublas -lcublasLt -ldl -lcurand
//   cpp/featurise/af3-featurise <dir> --no-weights --family=protenix2 --job=fixtures/protenixperm/job.json
//   grad/test-protenixperm --input=<dir> --out=<case dir>
//   PYTHONPATH=~/beta/protenix-src ~/venv_protenix/bin/python grad/protenix_perm_oracle.py <case dir>
#include <fstream>
#include <random>
#include "../af3/src/common.cuh"
#include "protenixperm.h"

static void put(const std::string& path, const std::vector<double>& v) {
  std::ofstream f(path, std::ios::binary); f.write((const char*)v.data(), v.size() * 8);
}

// the symmetric namings of a residue (AF3's restype order), as swap groups: every combination of them
static std::vector<std::vector<std::pair<std::string, std::string>>> swapGroups(int aatype, bool dna, bool lig) {
  if (lig) return {{{"C1", "C3"}, {"O1", "O3"}}};                 // (glycerol, the job's only ligand)
  if (dna) return {};
  switch (aatype) {
    case 1: return {{{"NH1", "NH2"}}};                              // ARG
    case 3: return {{{"OD1", "OD2"}}};                              // ASP
    case 6: return {{{"OE1", "OE2"}}};                              // GLU
    case 10: return {{{"CD1", "CD2"}}};                             // LEU
    case 13: case 18: return {{{"CD1", "CD2"}, {"CE1", "CE2"}}};    // PHE, TYR
    case 19: return {{{"CG1", "CG2"}}};                             // VAL
  }
  return {};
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
            *sym = M.i("batch.features.symId"), *ri = M.i("batch.features.residueIndex"), *aat = M.i("batch.aatype"),
            *dna = M.i("batch.isDna"), *rna = M.i("batch.isRna"), *lig = M.i("batch.isLigand"), *mod = M.i("batch.isModified");
  const float* exists = M.f("batch.predDenseAtomMask");
  // the permutation's input, as train_core.cuh builds it
  of3::PermInput P; P.n = n; P.dense = D;
  P.ent.assign(ent, ent + n); P.sym.assign(sym, sym + n); P.asym.assign(asym, asym + n); P.ri.assign(ri, ri + n);
  const of3::Layout L = of3::makeLayout(n, D, exists, names, dna, rna, lig, mod, asym, nullptr);
  P.molTok.assign(n, 0); P.centre.assign(n, -1); P.ligand.assign(n, 0);
  { std::map<int, int> at; for (int t = 0; t < n; ++t) { P.molTok[t] = at[asym[t]]++; P.centre[t] = L.atomized[t] ? L.start[t] : L.lddtRep[t]; P.ligand[t] = lig[t] > 0; } }
  P.name.assign((size_t)n * D, "");
  for (size_t i = 0; i < (size_t)n * D; ++i) {
    if (!(exists[i] > 0)) continue;
    std::string nm; for (int c = 0; c < 4; ++c) { int ch = names[i * 4 + c]; if (ch > 0) nm += (char)(ch + 32); }
    P.name[i] = nm;
  }
  auto has = [&](int t, const std::string& nm) { for (int s = 0; s < D; ++s) if (P.name[(size_t)t * D + s] == nm) return true; return false; };
  auto slotOf = [&](int t, const std::string& nm) { for (int s = 0; s < D; ++s) if (P.name[(size_t)t * D + s] == nm) return (size_t)t * D + s; return (size_t)-1; };
  // the namings: each residue's swap groups, combined (and a C-terminal O/OXT where the layout has an OXT)
  for (int t = 0; t < n; ++t) {
    if (P.perms.count({asym[t], ri[t]})) continue;
    auto groups = swapGroups(aat[t], dna[t] > 0 || rna[t] > 0, lig[t] > 0);
    if (!lig[t] && has(t, "OXT")) groups.push_back({{"O", "OXT"}});
    if (dna[t] > 0 || rna[t] > 0) {   // (a phosphate's free oxygens, every order: OP1/OP2, and OP3 at a 5' end)
      std::vector<std::string> ox{"OP1", "OP2"}; if (has(t, "OP3")) ox.push_back("OP3");
      std::vector<std::vector<std::string>> namings{ox};
      std::vector<std::string> q = ox; std::sort(q.begin(), q.end());
      do { if (q != ox) namings.push_back(q); } while (std::next_permutation(q.begin(), q.end()));
      P.perms[{asym[t], ri[t]}] = namings;
      continue;
    }
    if (groups.empty()) continue;
    std::vector<std::string> base;
    for (auto& g : groups) for (auto& [a, b] : g) { base.push_back(a); base.push_back(b); }
    std::vector<std::vector<std::string>> namings{base};
    for (int mask = 1; mask < (1 << groups.size()); ++mask) {
      std::vector<std::string> nm;
      for (size_t g = 0; g < groups.size(); ++g)
        for (auto& [a, b] : groups[g]) { if (mask >> g & 1) { nm.push_back(b); nm.push_back(a); } else { nm.push_back(a); nm.push_back(b); } }
      namings.push_back(nm);
    }
    P.perms[{asym[t], ri[t]}] = namings;
  }
  // the truth: a 3.8 A walk of tokens, each token's atoms about it; 3% of the polymer atoms unresolved; float32 values
  std::mt19937_64 rng(11); std::normal_distribution<double> N(0, 1); std::uniform_real_distribution<double> U(0, 1);
  P.xt.assign((size_t)n * D * 3, 0); P.gm.assign((size_t)n * D, 0);
  double c[3] = {0, 0, 0};
  for (int t = 0; t < n; ++t) {
    double s[3] = {N(rng), N(rng), N(rng)}, sn = sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
    for (int p = 0; p < 3; ++p) c[p] += 3.8 * s[p] / sn;
    for (int k = 0; k < D; ++k) {
      const size_t i = (size_t)t * D + k;
      if (P.name[i].empty()) continue;
      for (int p = 0; p < 3; ++p) P.xt[i * 3 + p] = (float)(c[p] + 1.2 * N(rng));
      P.gm[i] = lig[t] ? 1 : U(rng) > 0.03;
    }
  }
  // the chains by asym: A, B (the protein's two), C (DNA), the glycerols
  std::vector<int> chains; for (int t = 0; t < n; ++t) if (chains.empty() || chains.back() != asym[t]) chains.push_back(asym[t]);
  const int aA = chains[0], aB = chains[1], aD = chains[3], aE = chains[4];
  std::map<int, int> firstOf; for (int t = n - 1; t >= 0; --t) firstOf[asym[t]] = t;
  struct Case { std::string label; std::vector<int> keep; bool spatial; bool swap; double noise; };
  std::vector<Case> cases;
  std::vector<int> all(n); for (int t = 0; t < n; ++t) all[t] = t;
  std::vector<int> noB; for (int t = 0; t < n; ++t) if (asym[t] != aB) noB.push_back(t);
  std::vector<int> part; for (int t = 0; t < n; ++t) {
    if (asym[t] == aA && P.molTok[t] > 11) continue;
    if (asym[t] == aB && P.molTok[t] < 4) continue;
    if (asym[t] == aE) continue;
    part.push_back(t);
  }
  cases.push_back({"swapped, everything", all, false, true, 0.3});
  cases.push_back({"swapped, everything, spatial", all, true, true, 0.3});
  cases.push_back({"swapped, without B, contiguous", noB, false, true, 0.3});
  cases.push_back({"swapped, without B, spatial", noB, true, true, 0.3});
  cases.push_back({"swapped, parts of A and B, no E", part, false, true, 0.3});
  cases.push_back({"unswapped, everything", all, false, false, 0.3});
  // (no symmetric copies: A and the DNA, spatially; no anchor: three tokens of each protein chain, nothing else)
  std::vector<int> ac, tiny;
  for (int t = 0; t < n; ++t) { if (asym[t] == aA || asym[t] == chains[2]) ac.push_back(t); if ((asym[t] == aA || asym[t] == aB) && P.molTok[t] < 3) tiny.push_back(t); }
  cases.push_back({"swapped, A and C, spatial", ac, true, true, 0.3});
  cases.push_back({"swapped, three tokens of A and B", tiny, false, true, 0.3});
  for (double sd : {2.0, 5.0, 10.0, 20.0}) for (int r = 0; r < 2; ++r)
    cases.push_back({"noise " + std::to_string((int)sd) + " A, " + (r ? "without B" : "everything"), r ? noB : all, false, r == 0, sd});
  int idx = 0;
  for (const Case& C : cases) {
    const std::vector<int>& keep = C.keep;
    const int m = (int)keep.size();
    // the prediction: each crop atom at its swap partner's truth (chain A at B's, B at A's, glycerol D at E's and its
    // ends swapped, ASP 2's OD1/OD2, B's PHE 4 ring), plus noise, then a rigid motion
    std::vector<double> xp((size_t)m * D * 3, 0);
    const double th = 0.7 + 0.3 * idx, ct = cos(th), st = sin(th);
    for (int k = 0; k < m; ++k) {
      const int t = keep[k];
      int ts = t;
      if (C.swap) {
        if (asym[t] == aA) ts = t + 16; else if (asym[t] == aB) ts = t - 16;
        else if (lig[t]) ts = firstOf[asym[t] == aD ? aE : aD] + (t - firstOf[asym[t]]);
      }
      for (int s = 0; s < D; ++s) {
        const size_t i = (size_t)t * D + s;
        if (P.name[i].empty()) continue;
        std::string nm = P.name[i];
        if (C.swap) {
          if (lig[t]) { if (nm == "C1") nm = "C3"; else if (nm == "C3") nm = "C1"; else if (nm == "O1") nm = "O3"; else if (nm == "O3") nm = "O1"; }
          if (t == 2 && (nm == "OD1" || nm == "OD2")) nm = nm == "OD1" ? "OD2" : "OD1";
          if (t == 16 + 4) { if (nm == "CD1") nm = "CD2"; else if (nm == "CD2") nm = "CD1"; else if (nm == "CE1") nm = "CE2"; else if (nm == "CE2") nm = "CE1"; }
        }
        size_t si = slotOf(ts, nm);
        if (lig[t]) { const int g0 = firstOf[asym[ts]]; for (int q = g0; q < g0 + 6 && si == (size_t)-1; ++q) si = slotOf(q, nm); }
        if (si == (size_t)-1) { fprintf(stderr, "no %s on token %d\n", nm.c_str(), ts); return 1; }
        double v[3]; for (int p = 0; p < 3; ++p) v[p] = P.xt[si * 3 + p] + C.noise * N(rng);
        const double w[3] = {ct * v[0] - st * v[1] + 5, st * v[0] + ct * v[1] - 3, v[2] + 7};
        for (int p = 0; p < 3; ++p) xp[((size_t)k * D + s) * 3 + p] = (float)w[p];
      }
    }
    // random.choice, replayed: the index drawn, written for the oracle
    std::mt19937_64 gen(100 + idx);
    std::vector<double> xt, gm; std::string text;
    const pxperm::Report R = pxperm::permuteTruth(P, keep, xp, xt, gm, gen, C.spatial, &text);
    printf("case %d (%s, %d tokens): %s\n", idx, C.label.c_str(), m, text.c_str());
    const std::string dir = out + "/case" + std::to_string(idx);
    if (system(("mkdir -p " + dir).c_str()) != 0) return 1;
    std::vector<double> kp(keep.begin(), keep.end());
    put(dir + "/keep.bin", kp); put(dir + "/xp.bin", xp); put(dir + "/ours_xt.bin", xt); put(dir + "/ours_gm.bin", gm);
    {
      std::ofstream f(dir + "/ours.txt");
      f << "spatial " << C.spatial << "\nanchor " << R.anchorPred << "\ncandidates";
      for (int a : R.anchorCandidates) f << " " << a;
      f << "\nmatch"; for (auto& [a, g] : R.match) f << " " << a << ":" << g;
      f << "\nflags " << R.symmetric << " " << R.failed << " " << R.permuted << " " << R.reverted
        << "\natoms " << R.residuesWithSymmetry << " " << R.residuesPermuted << "\nlabel " << C.label << "\n";
    }
    ++idx;
  }
  // the entry, shared by every case
  std::vector<double> tok((size_t)n * 9);
  for (int t = 0; t < n; ++t) {
    double* r = &tok[(size_t)t * 9];
    r[0] = asym[t]; r[1] = ent[t]; r[2] = ri[t]; r[3] = lig[t]; r[4] = dna[t]; r[5] = rna[t]; r[6] = aat[t];
    r[7] = P.molTok[t]; r[8] = P.centre[t] < 0 ? -1 : P.centre[t] - t * D;
  }
  { std::ofstream f(out + "/names.txt"); for (auto& s : P.name) f << (s.empty() ? "-" : s) << "\n"; }
  { std::ofstream f(out + "/perms.txt"); for (auto& [k, v] : P.perms) { f << k.first << " " << k.second; for (auto& nm : v) { f << " |"; for (auto& a : nm) f << " " << a; } f << "\n"; } }
  put(out + "/tok.bin", tok); put(out + "/xt.bin", P.xt); put(out + "/gm.bin", P.gm);
  put(out + "/dims.bin", {(double)n, (double)D});
  return 0;
}
