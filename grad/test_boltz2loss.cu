// Boltz-2's losses as boltz2loss.h computes them, on a real batch's layout (the kitchen sink featurised for boltz2
// reaches every branch: a modified residue as one token, DNA, RNA, ligands - one of them a chain of >= 3 atoms) with a
// synthetic truth, a perturbed prediction, B-factors and random logits: writes the case and its values and gradients
// for boltz2_loss_oracle.py, which calls Boltz-2's OWN loss functions (boltz 2.2.1) on it, to hold them to.
//
//   nvcc -O2 -std=c++17 -arch=sm_80 -o grad/test-boltz2loss grad/test_boltz2loss.cu -lcublas -lcublasLt -ldl -lcurand
//   cpp/featurise/af3-featurise <dir> --no-weights --family=boltz2 --job=fixtures/kitchen-sink-relabelled.json
//   grad/test-boltz2loss --input=<dir> --out=<case dir>
//   ~/venv_boltz/bin/python grad/boltz2_loss_oracle.py <case dir>
#include <fstream>
#include <random>
#include "../af3/src/common.cuh"
#include "boltz2loss.h"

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
  const int n = (int)M.meta("batch.tokens"), dense = (int)M.meta("batch.dense");
  const size_t A = (size_t)n * dense;
  const int* names = M.i("batch.refAtomNameChars");
  of3::Layout L = of3::makeLayout(n, dense, M.f("batch.predDenseAtomMask"), names, M.i("batch.isDna"),
                                  M.i("batch.isRna"), M.i("batch.isLigand"), M.i("batch.isModified"),
                                  M.i("batch.features.asymId"), nullptr);
  b2::Layout B = b2::makeLayout(L, names, M.i("batch.aatype"), M.i("batch.isModified"));
  // the truth, the prediction and the resolved mask as test-of3loss builds them (5% of the polymer atoms unresolved -
// every ligand atom resolved, since Boltz-2 gives an unresolved one an arbitrary frame: boltz2loss.h); B-factors
  // 0-120 A^2 with 10% zero (the masked ones)
  std::mt19937_64 rng(7); std::normal_distribution<double> N(0, 1); std::uniform_real_distribution<double> U(0, 1);
  const float* ref = M.f("batch.refPos");
  std::vector<double> xt(A * 3, 0), x(A * 3, 0), gm(A, 0), bf(A, 0);
  double c[3] = {0, 0, 0};
  for (int t = 0; t < n; ++t) {
    double s[3] = {N(rng), N(rng), N(rng)}, sn = sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
    for (int p = 0; p < 3; ++p) c[p] += 3.8 * s[p] / sn;
    for (int k = 0; k < dense; ++k) {
      const size_t i = (size_t)t * dense + k;
      if (!L.exists[i]) continue;
      for (int p = 0; p < 3; ++p) xt[i * 3 + p] = c[p] + 0.3 * ref[i * 3 + p];
      gm[i] = U(rng) > 0.05 || L.ligand[t];     // (a ligand atom resolved: an unresolved one's frame is undefined in boltz)
      bf[i] = U(rng) > 0.1 ? 120 * U(rng) : 0;
    }
  }
  const double th = 0.7, R[3][3] = {{cos(th), -sin(th), 0}, {sin(th), cos(th), 0}, {0, 0, 1}};
  for (size_t i = 0; i < A; ++i) {
    if (!L.exists[i]) continue;
    for (int p = 0; p < 3; ++p) { double v = 4.0 * (p + 1); for (int q = 0; q < 3; ++q) v += R[p][q] * xt[i * 3 + q]; x[i * 3 + p] = v + 1.0 * N(rng); }
  }
  auto gauss = [&](size_t len) { std::vector<double> v(len); for (double& e : v) e = 2 * N(rng); return v; };
  const int K = 64, PB = 50;
  // the per-token heads at the port's per-slot layout ([n, dense * bins]), every slot the same as the bundle's are
  auto tiled = [&](int bins) {
    auto one = gauss((size_t)n * bins);
    std::vector<double> v((size_t)n * dense * bins);
    for (int t = 0; t < n; ++t) for (int k = 0; k < dense; ++k) for (int b = 0; b < bins; ++b) v[((size_t)t * dense + k) * bins + b] = one[(size_t)t * bins + b];
    return v;
  };
  auto lDg = gauss((size_t)n * n * K), lPl = tiled(PB), lPde = gauss((size_t)n * n * K), lPae = gauss((size_t)n * n * K),
       lRs = tiled(2), lBf = gauss((size_t)n * K);
  const double sigma = 5.0;
  b2::DiffusionWeights W;
  std::vector<double> dx(A * 3, 0);
  auto D = b2::diffusionLoss(B, x, xt, gm, sigma, W, &dx);
  {
    // the trainer's smooth LDDT, on the device with OpenFold3's eps, against Boltz-2's own
    of3dev::SmoothLddt sl; sl.init(L, xt, gm);
    std::vector<double> dx2(A * 3, 0);
    auto D2 = b2::diffusionLoss(B, x, xt, gm, sigma, W, &dx2, 1, [&](double sc, std::vector<double>* g) { return sl.run(x, sc, g, 0); });
    double num = 0, den = 0; for (size_t i = 0; i < A * 3; ++i) { num += (dx2[i] - dx[i]) * (dx2[i] - dx[i]); den += dx[i] * dx[i]; }
    const double ev = fabs(D2.lddt - D.lddt) / D.lddt, eg = sqrt(num / den);
    printf("the device's smooth LDDT (OpenFold3's eps) against Boltz-2's: value %.2e, the diffusion gradient %.2e  %s\n",
           ev, eg, ev < 1e-6 && eg < 1e-5 ? "PASS" : "FAIL");
    sl.release();
    if (!(ev < 1e-6 && eg < 1e-5)) return 1;
  }
  std::vector<double> gDg(lDg.size(), 0), gPl(lPl.size(), 0), gPde(lPde.size(), 0), gPae(lPae.size(), 0), gRs(lRs.size(), 0), gBf(lBf.size(), 0);
  const double dg = b2::distogramLoss(B, xt, gm, lDg.data(), K, 1, gDg.data());
  const double pl = b2::plddtLoss(B, x, xt, gm, lPl.data(), PB, (size_t)dense * PB, 1, gPl.data());
  const double pde = b2::pdeLoss(B, x, xt, gm, lPde.data(), K, 1, gPde.data());
  const double pae = b2::paeLoss(B, x, xt, gm, lPae.data(), K, 1, gPae.data());
  const double rs = b2::resolvedLoss(B, gm, lRs.data(), (size_t)dense * 2, 1, gRs.data());
  const double bfl = b2::bfactorLoss(B, bf, lBf.data(), K, 1, gBf.data());
  int mo = 0, nu = 0, li = 0;
  for (int i = 0; i < n; ++i) { mo += M.i("batch.isModified")[i] > 0 && !L.ligand[i]; nu += L.nucleotide(i); li += L.ligand[i]; }
  printf("%d tokens (%d modified, %d nucleotide, %d ligand; %zu ligand chains of >= 3 atoms)\n", n, mo, nu, li, B.chains.size());
  printf("mse %.6f smooth_lddt %.6f total %.6f | distogram %.6f plddt %.6f pde %.6f pae %.6f resolved %.6f bfactor %.6f\n",
         D.mse, D.lddt, D.total, dg, pl, pde, pae, rs, bfl);
  // the case: slots, names, per-token fields; the oracle derives every selection itself, by Boltz-2's rules
  std::vector<double> exists(A), nm(A * 4), tok((size_t)n * 6);
  for (size_t i = 0; i < A; ++i) { exists[i] = L.exists[i]; for (int c4 = 0; c4 < 4; ++c4) nm[i * 4 + c4] = names[i * 4 + c4]; }
  for (int i = 0; i < n; ++i) {
    tok[i * 6 + 0] = M.i("batch.isDna")[i]; tok[i * 6 + 1] = M.i("batch.isRna")[i]; tok[i * 6 + 2] = M.i("batch.isLigand")[i];
    tok[i * 6 + 3] = M.i("batch.isModified")[i]; tok[i * 6 + 4] = M.i("batch.features.asymId")[i]; tok[i * 6 + 5] = M.i("batch.aatype")[i];
  }
  put(out + "/x.bin", x); put(out + "/xt.bin", xt); put(out + "/gm.bin", gm); put(out + "/bf.bin", bf); put(out + "/exists.bin", exists);
  put(out + "/names.bin", nm); put(out + "/tok.bin", tok);
  // our selections, which the oracle holds to its own: each token's distogram and centre atom and its frame, as slots
  std::vector<double> sel((size_t)n * 6);
  for (int i = 0; i < n; ++i) {
    sel[i * 6 + 0] = B.rep[i]; sel[i * 6 + 1] = B.center[i];
    for (int k = 0; k < 3; ++k) sel[i * 6 + 2 + k] = B.frame[i][k];
    sel[i * 6 + 5] = B.L->ligand[i] ? B.ligandChain[i] >= 0 : B.hasFrame[i];
  }
  put(out + "/sel.bin", sel);
  put(out + "/lDg.bin", lDg); put(out + "/lPl.bin", lPl); put(out + "/lPde.bin", lPde); put(out + "/lPae.bin", lPae);
  put(out + "/lRs.bin", lRs); put(out + "/lBf.bin", lBf);
  put(out + "/dx.bin", dx); put(out + "/gDg.bin", gDg); put(out + "/gPl.bin", gPl); put(out + "/gPde.bin", gPde);
  put(out + "/gPae.bin", gPae); put(out + "/gRs.bin", gRs); put(out + "/gBf.bin", gBf);
  put(out + "/values.bin", {D.mse, D.lddt, D.total, dg, pl, pde, pae, rs, bfl, sigma, (double)n, (double)dense});
  return 0;
}
