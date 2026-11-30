// AlphaFold 2's training losses as af2loss.h computes them, on a real structure (a PDB's atoms as the truth, chains
// numbered with AF2's 200-residue gap) and a prediction made from it: every structure-module iteration's backbone
// moved by an error that shrinks over the iterations (the first past FAPE's 10 A clamp), the last iteration's group
// frames and atoms perturbed (some ambiguous residues predicted in their alternative naming), angles near the truth's
// with random norms, random head logits and a random BERT-masked MSA. Writes the case, the truth it derived, and its
// values and gradients for grad/af2_loss_oracle.py, which runs DeepMind's own loss code under jax.grad to hold them to.
//
//   nvcc -O2 -std=c++17 -o grad/test-af2loss grad/test_af2loss.cu
//   grad/test-af2loss --pdb=fixtures/1brs-crystal.pdb --out=<dir> [--clamped=0.9] [--seed=1] [--max-res=N]
//   PYTHONPATH=<alphafold checkout> ~/.venv-lfjax/bin/python grad/af2_loss_oracle.py <dir>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include "af2loss.h"

using namespace grad::af2loss;

static void put(const std::string& path, const std::vector<double>& v) {
  std::ofstream f(path, std::ios::binary); f.write((const char*)v.data(), v.size() * 8);
}
static void puti(const std::string& path, const std::vector<int>& v) {
  std::vector<double> d(v.begin(), v.end()); put(path, d);
}

// a PDB's standard residues into atom37 (the first altloc; chains offset by AF2's 200)
static void readPdb(const std::string& path, int maxRes, std::vector<int>& aa, std::vector<double>& ri,
                    std::vector<double>& pos, std::vector<double>& mask) {
  std::ifstream f(path);
  if (!f) { fprintf(stderr, "Error: cannot read %s\n", path.c_str()); exit(1); }
  std::map<std::string, int> res, atom;
  for (int t = 0; t < 21; ++t) res[AF2T_RESNAMES[t]] = t;
  for (int k = 0; k < 37; ++k) atom[AF2T_ATOM37_NAMES[k]] = k;
  std::string line, lastKey; char lastChain = 0; int chainIdx = -1, offset = 0;
  while (std::getline(f, line)) {
    if (line.compare(0, 4, "ATOM") != 0 || line.size() < 54) continue;
    if (line[16] != ' ' && line[16] != 'A') continue;
    std::string rn = line.substr(17, 3), an = line.substr(12, 4);
    an.erase(0, an.find_first_not_of(' ')); an.erase(an.find_last_not_of(' ') + 1);
    if (!res.count(rn) || rn == "UNK") continue;
    const char chain = line[21];
    const std::string key = line.substr(21, 6);
    const int num = std::stoi(line.substr(22, 4));
    if (key != lastKey) {
      if ((int)aa.size() == maxRes) break;
      if (chain != lastChain) { ++chainIdx; offset = chainIdx * 200; lastChain = chain; }
      aa.push_back(res[rn]); ri.push_back(num + offset);
      pos.resize(aa.size() * 111, 0); mask.resize(aa.size() * 37, 0);
      lastKey = key;
    }
    if (!atom.count(an)) continue;
    const size_t i = aa.size() - 1; const int k = atom[an];
    for (int c = 0; c < 3; ++c) pos[i * 111 + k * 3 + c] = std::stod(line.substr(30 + 8 * c, 8));
    mask[i * 37 + k] = 1;
  }
}

// a random rotation of about `angle` radians (axis-angle), composed onto r's rotation; translation moved by `shift`
static void perturb(double* r, double angle, double shift, std::mt19937_64& g) {
  std::normal_distribution<double> N(0, 1);
  double ax[3] = {N(g), N(g), N(g)}, n = std::sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]);
  for (double& v : ax) v /= n;
  const double th = angle * N(g), c = std::cos(th), s = std::sin(th), C = 1 - c;
  const double Q[9] = {c + ax[0] * ax[0] * C, ax[0] * ax[1] * C - ax[2] * s, ax[0] * ax[2] * C + ax[1] * s,
                       ax[1] * ax[0] * C + ax[2] * s, c + ax[1] * ax[1] * C, ax[1] * ax[2] * C - ax[0] * s,
                       ax[2] * ax[0] * C - ax[1] * s, ax[2] * ax[1] * C + ax[0] * s, c + ax[2] * ax[2] * C};
  double R[9];
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) R[i * 3 + j] = Q[i * 3] * r[j] + Q[i * 3 + 1] * r[3 + j] + Q[i * 3 + 2] * r[6 + j];
  std::copy(R, R + 9, r);
  for (int k = 0; k < 3; ++k) r[9 + k] += shift * N(g);
}

int main(int argc, char** argv) {
  std::string pdb, out; double clamped = 0.9; int seed = 1, maxRes = 1 << 30;
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--pdb=", 6)) pdb = argv[i] + 6;
    else if (!strncmp(argv[i], "--out=", 6)) out = argv[i] + 6;
    else if (!strncmp(argv[i], "--clamped=", 10)) clamped = atof(argv[i] + 10);
    else if (!strncmp(argv[i], "--seed=", 7)) seed = atoi(argv[i] + 7);
    else if (!strncmp(argv[i], "--max-res=", 10)) maxRes = atoi(argv[i] + 10);
    else { fprintf(stderr, "Error: unknown flag %s\n", argv[i]); return 1; }
  }
  if (pdb.empty() || out.empty()) { fprintf(stderr, "usage: test-af2loss --pdb=<file> --out=<dir> [--clamped=0.9] [--seed=1] [--max-res=N]\n"); return 1; }
  std::vector<int> aa; std::vector<double> ri, pos37, mask37;
  readPdb(pdb, maxRes, aa, ri, pos37, mask37);
  const int L = (int)aa.size(), NL = 8, S = 16;
  Truth T = makeTruth(L, aa, ri, pos37, mask37, 2.0);
  T.useClampedFape = clamped;
  std::mt19937_64 g(seed);
  std::normal_distribution<double> N(0, 1); std::uniform_real_distribution<double> U(0, 1);
  // the prediction
  std::vector<double> traj((size_t)NL * L * 12), sc((size_t)L * 96), x14((size_t)L * 42, 0), ang((size_t)NL * L * 14), un((size_t)NL * L * 14);
  for (int l = 0; l < NL; ++l)
    for (int i = 0; i < L; ++i) {
      double* r = &traj[((size_t)l * L + i) * 12];
      std::copy(&T.gtFrames[(size_t)i * 96], &T.gtFrames[(size_t)i * 96] + 12, r);
      const double f = 1.0 - (double)l / NL;
      perturb(r, 0.6 * f, l == 0 ? 9.0 : 4.0 * f + 0.3, g);
    }
  std::vector<int> useAlt(L, 0);
  for (int i = 0; i < L; ++i) {
    bool amb = false;
    for (int k = 0; k < 14; ++k) amb |= T.ambiguous14[i * 14 + k] > 0;
    useAlt[i] = amb && U(g) < 0.5;
    for (int k = 0; k < 14; ++k)
      for (int c = 0; c < 3; ++c) {
        const double base = useAlt[i] ? T.altPos14[(size_t)i * 42 + k * 3 + c] : T.pos14[(size_t)i * 42 + k * 3 + c];
        const double ca = T.pos37[(size_t)i * 111 + 3 + c];
        x14[(size_t)i * 42 + k * 3 + c] = T.atomExists14[i * 14 + k] * ((T.exists14[i * 14 + k] > 0 ? base : ca + 1.5 * N(g)) + 0.4 * N(g));
      }
    for (int q = 0; q < 8; ++q) {
      double* r = &sc[(size_t)i * 96 + q * 12];
      std::copy(&T.gtFrames[(size_t)i * 96 + q * 12], &T.gtFrames[(size_t)i * 96 + q * 12] + 12, r);
      perturb(r, 0.3, 0.6, g);
    }
  }
  for (int l = 0; l < NL; ++l)
    for (int i = 0; i < L; ++i)
      for (int k = 0; k < 7; ++k) {
        double s = 0, c = 1;
        if (k >= 3) { s = T.chi[(size_t)i * 8 + (k - 3) * 2]; c = T.chi[(size_t)i * 8 + (k - 3) * 2 + 1]; }
        const double th = std::atan2(s, c) + 0.8 * N(g) + (k >= 3 && U(g) < 0.2 ? 3.14159265358979 : 0);
        const size_t o = ((size_t)l * L + i) * 14 + k * 2;
        ang[o] = std::sin(th); ang[o + 1] = std::cos(th);
        const double nm = 0.5 + U(g);
        un[o] = nm * ang[o]; un[o + 1] = nm * ang[o + 1];
      }
  auto randn = [&](size_t n) { std::vector<double> v(n); for (auto& e : v) e = 2 * N(g); return v; };
  std::vector<double> dg = randn((size_t)L * L * 64), msa = randn((size_t)S * L * 23), pl = randn((size_t)L * 50),
                      rs = randn((size_t)L * 37), pae = randn((size_t)L * L * 64), bert((size_t)S * L);
  std::vector<int> tm((size_t)S * L);
  for (size_t r = 0; r < tm.size(); ++r) { tm[r] = (int)(U(g) * 23) % 23; bert[r] = U(g) < 0.15 ? 1 : 0; }
  Pred P;
  P.L = L; P.layers = NL; P.msaRows = S;
  P.traj = traj.data(); P.scFrames = sc.data(); P.pos14 = x14.data(); P.angles = ang.data(); P.unnormAngles = un.data();
  P.distogram = dg.data(); P.maskedMsa = msa.data(); P.trueMsa = tm.data(); P.bertMask = bert.data(); P.plddt = pl.data();
  P.resolved = rs.data(); P.pae = pae.data();
  Weights W; W.pae = 0.1;            // every term on
  Grads G;
  Terms t = af2Loss(T, P, W, G);
  int nAlt = 0;
  for (double a : t.altNamingIsBetter) nAlt += a > 0;
  printf("L %d  bbFape %.6f (last %.6f)  scFape %.6f  chi %.6f  norm %.6f  violation %.6f (cn %.4g cacn %.4g cnca %.4g clash %.4g within %.4g)\n",
         L, t.bbFape, t.bbFapeLast, t.scFape, t.chi, t.angleNorm, t.violation, t.bondCN, t.angleCACN, t.angleCNCA, t.clash, t.within);
  printf("distogram %.6f  maskedMsa %.6f  plddt %.6f  resolved %.6f  pae %.6f  total %.6f  (alt naming better: %d)\n",
         t.distogram, t.maskedMsa, t.plddt, t.resolved, t.pae, t.total, nAlt);
  // the case
  const std::string D = out + "/";
  if (system(("mkdir -p " + out).c_str()) != 0) return 1;
  put(D + "meta.bin", {(double)L, (double)NL, (double)S, T.resolution, T.useClampedFape});
  puti(D + "aatype.bin", aa); put(D + "residue_index.bin", ri); put(D + "pos37.bin", pos37); put(D + "mask37.bin", mask37);
  put(D + "traj.bin", traj); put(D + "sc_frames.bin", sc); put(D + "pos14.bin", x14); put(D + "angles.bin", ang); put(D + "unnorm.bin", un);
  put(D + "distogram.bin", dg); put(D + "masked_msa.bin", msa); puti(D + "true_msa.bin", tm); put(D + "bert_mask.bin", bert);
  put(D + "plddt.bin", pl); put(D + "resolved.bin", rs); put(D + "pae.bin", pae);
  // the truth it derived
  put(D + "t_gt_frames.bin", T.gtFrames); put(D + "t_alt_frames.bin", T.altFrames); put(D + "t_frame_exists.bin", T.frameExists);
  put(D + "t_pos14.bin", T.pos14); put(D + "t_alt_pos14.bin", T.altPos14); put(D + "t_exists14.bin", T.exists14);
  put(D + "t_alt_exists14.bin", T.altExists14); put(D + "t_chi.bin", T.chi); put(D + "t_chi_mask.bin", T.chiMask);
  put(D + "t_pseudo_beta.bin", T.pseudoBeta); put(D + "t_pseudo_beta_mask.bin", T.pseudoBetaMask);
  put(D + "t_alt_better.bin", t.altNamingIsBetter); put(D + "t_lddt_ca.bin", t.lddtCa);
  // the values and gradients
  put(D + "values.bin", {t.bbFape, t.bbFapeLast, t.scFape, t.chi, t.angleNorm, t.violation, t.distogram, t.maskedMsa,
                          t.plddt, t.resolved, t.pae, t.structure, t.total});
  put(D + "g_traj.bin", G.traj); put(D + "g_sc_frames.bin", G.scFrames); put(D + "g_pos14.bin", G.pos14);
  put(D + "g_angles.bin", G.angles); put(D + "g_unnorm.bin", G.unnormAngles); put(D + "g_distogram.bin", G.distogram);
  put(D + "g_masked_msa.bin", G.maskedMsa); put(D + "g_plddt.bin", G.plddt); put(D + "g_resolved.bin", G.resolved);
  put(D + "g_pae.bin", G.pae);
  printf("wrote %s\n", out.c_str());
  return 0;
}
