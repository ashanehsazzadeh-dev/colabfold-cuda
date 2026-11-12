// OpenFold3's losses as of3loss.h computes them, on a real batch's layout (any featurised AF3-lineage input - the
// kitchen sink reaches every branch: modified residues, DNA, RNA, ligands, token bonds) with a synthetic truth, a
// perturbed prediction and random logits: writes the case and its values and gradients for of3_loss_oracle.py, a
// line-by-line transcription of openfold3/core/loss in torch, to hold them to.
//
//   nvcc -O2 -std=c++17 -arch=sm_80 -o grad/test-of3loss grad/test_of3loss.cu -lcublas -lcublasLt -ldl -lcurand
//   grad/test-of3loss --input=<featurised dir> --out=<dir> [--bonds=<bonds.txt>]
//
// and RF3's own (rf3loss.h, for rf3_loss_reference.py): the diffusion loss with its smooth LDDT pairs, host and device,
// and its 65-class distogram;
// and Protenix's own two (pxloss.h), for protenix_loss_reference.py: its bond loss over --bonds= (make_of3_example.py's
// format, the case's covalent ligand-polymer bonds), its PAE over its own frames
//   python grad/of3_loss_oracle.py <dir>
#include <fstream>
#include <random>
#include "../af3/src/common.cuh"
#include "of3loss.h"
#include "pxloss.h"
#include "rf3loss.h"

static void put(const std::string& path, const std::vector<double>& v) {
  std::ofstream f(path, std::ios::binary); f.write((const char*)v.data(), v.size() * 8);
}

int main(int argc, char** argv) {
  std::string input, out, bondsPath;
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--bonds=", 8)) bondsPath = argv[i] + 8;
    else if (!strncmp(argv[i], "--input=", 8)) input = argv[i] + 8;
    else if (!strncmp(argv[i], "--out=", 6)) out = argv[i] + 6;
  }
  if (input.empty() || out.empty()) { fprintf(stderr, "--input= and --out= are required\n"); return 1; }
  M.load(input);
  const int n = (int)M.meta("batch.tokens"), dense = (int)M.meta("batch.dense");
  const size_t A = (size_t)n * dense;
  of3::Layout L = of3::makeLayout(n, dense, M.f("batch.predDenseAtomMask"), M.i("batch.refAtomNameChars"), M.i("batch.isDna"),
                                  M.i("batch.isRna"), M.i("batch.isLigand"), M.i("batch.isModified"),
                                  M.i("batch.features.asymId"), M.has("batch.bondMatrix") ? M.f("batch.bondMatrix") : nullptr);
  // a synthetic truth: each token's conformer (ref_pos) about a 3.8 A random walk; a prediction rotated, moved and
  // perturbed (1 A); 5% of the atoms unresolved
  std::mt19937_64 rng(7); std::normal_distribution<double> N(0, 1); std::uniform_real_distribution<double> U(0, 1);
  const float* ref = M.f("batch.refPos");
  std::vector<double> xt(A * 3, 0), x(A * 3, 0), gm(A, 0);
  double c[3] = {0, 0, 0};
  for (int t = 0; t < n; ++t) {
    double s[3] = {N(rng), N(rng), N(rng)}, sn = sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
    for (int p = 0; p < 3; ++p) c[p] += 3.8 * s[p] / sn;
    for (int k = 0; k < dense; ++k) {
      const size_t i = (size_t)t * dense + k;
      if (!L.exists[i]) continue;
      for (int p = 0; p < 3; ++p) xt[i * 3 + p] = c[p] + 0.3 * ref[i * 3 + p];
      gm[i] = U(rng) > 0.05;
    }
  }
  const double th = 0.7, R[3][3] = {{cos(th), -sin(th), 0}, {sin(th), cos(th), 0}, {0, 0, 1}};
  for (size_t i = 0; i < A; ++i) {
    if (!L.exists[i]) continue;
    for (int p = 0; p < 3; ++p) { double v = 4.0 * (p + 1); for (int q = 0; q < 3; ++q) v += R[p][q] * xt[i * 3 + q]; x[i * 3 + p] = v + 1.0 * N(rng); }
  }
  auto gauss = [&](size_t len) { std::vector<double> v(len); for (double& e : v) e = 2 * N(rng); return v; };
  const int K = 64;
  auto lDg = gauss((size_t)n * n * K), lPl = gauss(A * 50), lPde = gauss((size_t)n * n * K), lPae = gauss((size_t)n * n * K), lRs = gauss(A * 2);
  // our values and gradients
  of3::DiffusionWeights W; W.bond = 1;          // (the bond term on, so the oracle checks it)
  const double t = 5.0;
  std::vector<double> dx(A * 3, 0);
  auto D = of3::diffusionLoss(L, x, xt, gm, t, W, &dx);
  // (and with the bond term off - Protenix's base training weighs it 0 - for protenix_loss_reference.py)
  std::vector<double> dx0(A * 3, 0);
  of3::DiffusionWeights W0; W0.bond = 0;
  const auto D0 = of3::diffusionLoss(L, x, xt, gm, t, W0, &dx0);
  {
    // the device's smooth LDDT against the host's (the trainer's path)
    of3dev::SmoothLddt sl; sl.init(L, xt, gm);
    std::vector<double> dx2(A * 3, 0);
    auto D2 = of3::diffusionLoss(L, x, xt, gm, t, W, &dx2, 1,
                                 [&](double sc, std::vector<double>* g) { return sl.run(x, sc, g, 0); });
    double num = 0, den = 0; for (size_t i = 0; i < A * 3; ++i) { num += (dx2[i] - dx[i]) * (dx2[i] - dx[i]); den += dx[i] * dx[i]; }
    const double ev = fabs(D2.lddt - D.lddt) / D.lddt, eg = sqrt(num / den);
    printf("device smooth LDDT against the host's: value %.2e, the whole diffusion gradient %.2e  %s\n", ev, eg, ev < 1e-12 && eg < 1e-12 ? "PASS" : "FAIL");
    if (!(ev < 1e-12 && eg < 1e-12)) return 1;
    // ...and its batched form (train-of3's): the positions float on the device, two samples a launch, the pair terms in
    // float - held to the host's float64 at float's bar
    {
      std::vector<float> xf(x.begin(), x.end());
      float* xd = nullptr; cudaMalloc(&xd, xf.size() * 4 * 2);
      cudaMemcpy(xd, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice);
      cudaMemcpy(xd + xf.size(), xf.data(), xf.size() * 4, cudaMemcpyHostToDevice);
      sl.runBatch(std::vector<const float*>{xd, xd + xf.size()}, true, 0);
      cudaDeviceSynchronize();
      std::vector<double> dx3(A * 3, 0);
      auto D3 = of3::diffusionLoss(L, x, xt, gm, t, W, &dx3, 1,
                                   [&](double sc, std::vector<double>* g) { if (g) sl.addGrad(1, sc, *g); return sl.value(1); });
      double n3 = 0, d3 = 0; for (size_t i = 0; i < A * 3; ++i) { n3 += (dx3[i] - dx[i]) * (dx3[i] - dx[i]); d3 += dx[i] * dx[i]; }
      const double ev3 = fabs(D3.lddt - D.lddt) / D.lddt, eg3 = sqrt(n3 / d3), e01 = fabs(sl.value(0) - sl.value(1));
      const bool ok3 = ev3 < 1e-5 && eg3 < 1e-4 && e01 < 1e-12;
      printf("device smooth LDDT batched (float): value %.2e, the whole diffusion gradient %.2e, its two samples %.1e apart  %s\n",
             ev3, eg3, e01, ok3 ? "PASS" : "FAIL");
      cudaFree(xd);
      if (!ok3) return 1;
    }
    sl.release();
  }
  std::vector<double> gDg(lDg.size(), 0), gPl(lPl.size(), 0), gPde(lPde.size(), 0), gPae(lPae.size(), 0), gRs(lRs.size(), 0);
  const double dg = of3::distogramLoss(L, xt, gm, lDg.data(), K, 1, gDg.data());
  const double pl = of3::plddtLoss(L, x, xt, gm, lPl.data(), 50, 1, gPl.data());
  const double pde = of3::pdeLoss(L, x, xt, gm, lPde.data(), K, 1, gPde.data());
  const double pae = of3::paeLoss(L, x, xt, gm, lPae.data(), K, 1, gPae.data());
  const double rs = of3::resolvedLoss(L, gm, lRs.data(), 1, gRs.data());
  size_t nb = 0; for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) nb += L.ligand[i] && !L.ligand[j] && !L.bondTok.empty() && L.bondTok[(size_t)i * n + j];
  int at = 0, nu = 0, li = 0; for (int i = 0; i < n; ++i) { at += L.atomized[i]; nu += L.nucleotide(i); li += L.ligand[i]; }
  printf("%d tokens (%d atomised, %d nucleotide, %d ligand), %zu ligand-polymer token bonds\n", n, at, nu, li, nb);
  printf("mse %.6f bond %.6f smooth_lddt %.6f total %.6f | distogram %.6f plddt %.6f pde %.6f pae %.6f resolved %.6f\n",
         D.mse, D.bond, D.lddt, D.total, dg, pl, pde, pae, rs);
  // the case and our answers
  std::vector<double> exists(A), names(A * 4), tok(n * 7);
  const int* nm = M.i("batch.refAtomNameChars"); const int* aat = M.i("batch.aatype");
  for (size_t i = 0; i < A; ++i) { exists[i] = L.exists[i]; for (int c4 = 0; c4 < 4; ++c4) names[i * 4 + c4] = nm[i * 4 + c4]; }
  for (int i = 0; i < n; ++i) {
    tok[i * 7 + 0] = M.i("batch.isDna")[i]; tok[i * 7 + 1] = M.i("batch.isRna")[i]; tok[i * 7 + 2] = M.i("batch.isLigand")[i];
    tok[i * 7 + 3] = M.i("batch.isModified")[i]; tok[i * 7 + 4] = M.i("batch.features.asymId")[i]; tok[i * 7 + 5] = aat[i];
    tok[i * 7 + 6] = 0;
  }
  std::vector<double> bonds((size_t)n * n); for (size_t i = 0; i < bonds.size(); ++i) bonds[i] = L.bondTok.empty() ? 0 : L.bondTok[i];
  put(out + "/x.bin", x); put(out + "/xt.bin", xt); put(out + "/gm.bin", gm); put(out + "/exists.bin", exists);
  put(out + "/names.bin", names); put(out + "/tok.bin", tok); put(out + "/bonds.bin", bonds);
  put(out + "/lDg.bin", lDg); put(out + "/lPl.bin", lPl); put(out + "/lPde.bin", lPde); put(out + "/lPae.bin", lPae); put(out + "/lRs.bin", lRs);
  put(out + "/dx.bin", dx); put(out + "/gDg.bin", gDg); put(out + "/gPl.bin", gPl); put(out + "/gPde.bin", gPde); put(out + "/gPae.bin", gPae); put(out + "/gRs.bin", gRs);
  put(out + "/values.bin", {D.mse, D.bond, D.lddt, D.total, dg, pl, pde, pae, rs, t, (double)n, (double)dense});
  put(out + "/dx0.bin", dx0); put(out + "/values0.bin", {D0.mse, D0.lddt, D0.total});
  // RF3's own: its smooth LDDT's pairs (host and device), and its 65-class distogram
  {
    of3::DiffusionWeights Wr; Wr.rf3Lddt = true;
    std::vector<double> dxr(A * 3, 0);
    const auto Dr = of3::diffusionLoss(L, x, xt, gm, t, Wr, &dxr);
    of3dev::SmoothLddt sr; sr.init(L, xt, gm, true);
    std::vector<double> dxr2(A * 3, 0);
    const auto Dr2 = of3::diffusionLoss(L, x, xt, gm, t, Wr, &dxr2, 1, [&](double sc, std::vector<double>* g) { return sr.run(x, sc, g, 0); });
    double num = 0, den = 0; for (size_t i = 0; i < A * 3; ++i) { num += (dxr2[i] - dxr[i]) * (dxr2[i] - dxr[i]); den += dxr[i] * dxr[i]; }
    const double ev = fabs(Dr2.lddt - Dr.lddt) / Dr.lddt, eg = sqrt(num / den);
    printf("RF3's smooth LDDT, device against host: value %.2e, the whole diffusion gradient %.2e  %s\n", ev, eg, ev < 1e-12 && eg < 1e-12 ? "PASS" : "FAIL");
    {   // (and the batched float form the trainer runs)
      std::vector<float> xf(x.begin(), x.end());
      float* xd = nullptr; cudaMalloc(&xd, xf.size() * 4);
      cudaMemcpy(xd, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice);
      sr.runBatch(std::vector<const float*>{xd}, true, 0); cudaDeviceSynchronize();
      std::vector<double> dxr3(A * 3, 0);
      const auto Dr3 = of3::diffusionLoss(L, x, xt, gm, t, Wr, &dxr3, 1, [&](double sc, std::vector<double>* g) { if (g) sr.addGrad(0, sc, *g); return sr.value(0); });
      double n3 = 0, d3 = 0; for (size_t i = 0; i < A * 3; ++i) { n3 += (dxr3[i] - dxr[i]) * (dxr3[i] - dxr[i]); d3 += dxr[i] * dxr[i]; }
      const double ev3 = fabs(Dr3.lddt - Dr.lddt) / Dr.lddt, eg3 = sqrt(n3 / d3);
      printf("RF3's smooth LDDT, batched (float) against host: value %.2e, gradient %.2e  %s\n", ev3, eg3, ev3 < 1e-5 && eg3 < 1e-4 ? "PASS" : "FAIL");
      cudaFree(xd);
      if (!(ev < 1e-12 && eg < 1e-12 && ev3 < 1e-5 && eg3 < 1e-4)) return 1;
    }
    sr.release();
    auto lD65 = gauss((size_t)n * n * 65);
    std::vector<double> gD65(lD65.size(), 0);
    const double dg65 = rf3::distogramLoss(L, xt, gm, lD65.data(), 65, 1, gD65.data());
    printf("RF3's: mse %.6f smooth_lddt %.6f total %.6f | distogram (65) %.6f\n", Dr.mse, Dr.lddt, Dr.total, dg65);
    put(out + "/dxRf3.bin", dxr); put(out + "/lD65.bin", lD65); put(out + "/gD65.bin", gD65);
    put(out + "/rf3Values.bin", {Dr.mse, Dr.lddt, Dr.total, dg65});
    std::vector<double> rep(A, 0), tokOf(A, 0);
    { std::vector<int> ri; std::vector<char> ok; of3::reps(L, std::vector<double>(A, 1.0), ri, ok); for (int i = 0; i < n; ++i) if (ri[i] >= 0) rep[ri[i]] = 1; }
    for (size_t i = 0; i < A; ++i) tokOf[i] = (double)(i / dense);
    put(out + "/rep.bin", rep);
    // RF3's noise start (rf3::noiseStart) on a resolved mask with whole tokens out - three protein tokens, a ligand
    // atom, and every token of one chain (asym 5: the RNA) - beside the case's scattered unresolved atoms
    std::vector<double> gmS(gm);
    const int* as = M.i("batch.features.asymId");
    int lig = -1; for (int i = 0; i < n && lig < 0; ++i) if (L.ligand[i]) lig = i;
    for (int i = 0; i < n; ++i) {
      const bool out = i == 5 || i == 6 || i == 40 || i == lig || as[i] == 5;
      if (out) for (int k = 0; k < dense; ++k) gmS[(size_t)i * dense + k] = 0;
    }
    const auto start = rf3::noiseStart(L, std::vector<int>(as, as + n), xt, gmS);
    put(out + "/gmS.bin", gmS); put(out + "/rf3Start.bin", start);
  }
  // Protenix's own: the bond loss (scale 1: its gradient that of the noise-weighted value) and the PAE
  {
    px::Bonds pb;
    if (!bondsPath.empty())
      pb = px::resolve(bondsPath, n, dense, M.f("batch.predDenseAtomMask"), M.i("batch.refAtomNameChars"), M.i("batch.features.asymId"),
                       M.i("batch.features.residueIndex"));
    std::vector<double> gB(A * 3, 0), pairs;
    const auto B = px::loss(pb, x, xt, gm, t, 16, 1, &gB);
    for (const auto& p : pb) { pairs.push_back(p[0]); pairs.push_back(p[1]); }
    const auto F = px::frames(L, M.i("batch.refAtomNameChars"), M.f("batch.refPos"), M.f("batch.refMask"), M.i("batch.refSpaceUid"));
    std::vector<double> gPx(lPae.size(), 0);
    const double pxPae = px::paeLoss(F, n, x, xt, gm, lPae.data(), K, 1, gPx.data());
    int framed = 0; for (int i = 0; i < n; ++i) framed += F.has[i];
    printf("Protenix's own: %zu ligand-polymer bonds, bond %.6f (x w(sigma) %.6f); %d of %d tokens framed, pae %.6f\n", pb.size(), B.mean,
           B.weighted, framed, n, pxPae);
    put(out + "/pxBonds.bin", pairs); put(out + "/gPxBond.bin", gB); put(out + "/gPxPae.bin", gPx);
    put(out + "/pxValues.bin", {B.mean, B.weighted, pxPae, (double)framed});
    const float* rp = M.f("batch.refPos"); const float* rm = M.f("batch.refMask"); const int* ru = M.i("batch.refSpaceUid");
    put(out + "/refPos.bin", std::vector<double>(rp, rp + A * 3)); put(out + "/refMask.bin", std::vector<double>(rm, rm + A));
    const int* re = M.i("batch.refElement");
    put(out + "/uid.bin", std::vector<double>(ru, ru + A)); put(out + "/element.bin", std::vector<double>(re, re + A));
  }
  return 0;
}
