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
#include <algorithm>
#include <fstream>
#include <random>
#include "../af3/src/common.cuh"
#include "of3loss.h"
#include "pxloss.h"
#include "rf3loss.h"
#include "rf3sym.h"
#include "rf3chiral.cuh"

static void put(const std::string& path, const std::vector<double>& v) {
  std::ofstream f(path, std::ios::binary); f.write((const char*)v.data(), v.size() * 8);
}

int main(int argc, char** argv) {
  std::string input, out, bondsPath, framesPath;
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--bonds=", 8)) bondsPath = argv[i] + 8;
    else if (!strncmp(argv[i], "--frames=", 9)) framesPath = argv[i] + 9;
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
    // RF3's crop cap (rf3::capAtoms) on three crops: every token about a spatial crop's centre token, every token about
    // the mean of their centres (a truth with every atom resolved: one unresolved centre makes every distance NaN, whose
    // order numpy leaves to its sort), and two tokens in three about a ligand atom's token
    {
      int total = 0; for (size_t i = 0; i < A; ++i) total += L.exists[i];
      std::vector<int> all(n); for (int t = 0; t < n; ++t) all[t] = t;
      std::vector<int> some; for (int t = 0; t < n; ++t) if (t % 3) some.push_back(t);
      auto cA = [&](int t) { return L.atomized[t] ? L.start[t] : L.lddtRep[t]; };
      int prot = -1, ligt = -1;
      for (int t = 0; t < n; ++t) {
        if (prot < 0 && L.protein[t] && cA(t) >= 0 && gm[cA(t)] > 0) prot = t;
        if (L.ligand[t] && t % 3 && cA(t) >= 0 && gm[cA(t)] > 0) ligt = t;
      }
      const std::vector<double> full(A, 1.0);
      std::vector<double> cases{3};
      auto one = [&](const std::vector<int>& keep, int centre, bool useFull, int maxA) {
        const auto out = rf3::capAtoms(L, keep, centre, xt, useFull ? full : gm, maxA);
        cases.insert(cases.end(), {(double)maxA, (double)centre, (double)useFull, (double)keep.size()});
        cases.insert(cases.end(), keep.begin(), keep.end());
        cases.push_back((double)out.size()); cases.insert(cases.end(), out.begin(), out.end());
        return out.size();
      };
      const size_t a1 = one(all, prot, false, total / 2), a2 = one(all, -1, true, total / 3), a3 = one(some, ligt, false, total / 4);
      printf("RF3's crop cap: %d atoms, cut to %zu / %zu / %zu of %d / %d / %zu tokens\n", total, a1, a2, a3, n, n, some.size());
      put(out + "/capCases.bin", cases);
    }
    // RF3's chirality term (rf3chiral.cuh, the denoiser's input) on the case's prediction scaled as a noisy sample is
    // (1/16) and on the truth's, with the input's centres and ideal angles
    if (M.has("chiral.centers")) {
      const int count = (int)M.meta("chiral.count"); const int* cc = M.i("chiral.centers"); const float* ang = M.f("chiral.angles");
      std::vector<int> centres(cc, cc + (size_t)count * 4), offsets(A + 1, 0), entries((size_t)count * 4);
      for (int v : centres) offsets[v + 1]++;
      for (size_t i = 0; i < A; ++i) offsets[i + 1] += offsets[i];
      std::vector<int> fill(offsets.begin(), offsets.end() - 1);
      for (size_t i = 0; i < centres.size(); ++i) entries[fill[centres[i]]++] = (int)i;
      std::vector<double> angles(ang, ang + count), pos(2 * A * 3);
      for (size_t i = 0; i < A * 3; ++i) { pos[i] = x[i] / 16; pos[A * 3 + i] = xt[i] / 16; }
      auto dev = [](const auto& v) { using T = typename std::decay_t<decltype(v)>::value_type; T* d; cudaMalloc(&d, std::max<size_t>(v.size(), 1) * sizeof(T));
                                     cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice); return d; };
      double *dp = dev(pos), *da = dev(angles), *dg; int *dc = dev(centres), *dof = dev(offsets), *den = dev(entries);
      cudaMalloc(&dg, pos.size() * sizeof(double));
      rf3c::chiralGradK<double><<<(unsigned)((2 * A + 255) / 256), 256>>>(dp, dc, da, dof, den, A, 2 * A, dg);
      std::vector<double> gch(pos.size());
      cudaMemcpy(gch.data(), dg, gch.size() * sizeof(double), cudaMemcpyDeviceToHost);
      printf("RF3's chirality term: %d centres, on 2 samples\n", count);
      std::vector<double> cen(centres.begin(), centres.end());
      put(out + "/chPos.bin", pos); put(out + "/chCentres.bin", cen); put(out + "/chAngles.bin", angles); put(out + "/chGrad.bin", gch);
    }
    // RF3's confidence losses (rf3loss.h) - its frames the polymers' by name and --frames='s (rf3_frames.py) for the
    // atomised tokens - on the case's prediction and truth, 50 / 64 / 64 / 2 bins
    if (!framesPath.empty()) {
      std::vector<std::array<int, 4>> lf;
      { std::ifstream f(framesPath); std::array<int, 4> q; while (f >> q[0] >> q[1] >> q[2] >> q[3]) lf.push_back(q); }
      {   // (the port's own frames, rf3::atomFrames, against atomworks' - rf3_frames.py's - every one)
        auto mine = rf3::atomFrames(n, dense, M.f("batch.predDenseAtomMask"), M.i("batch.refElement"), M.i("batch.features.asymId"),
                                    M.i("batch.isLigand"), M.i("batch.isModified"), M.has("batch.bondMatrix") ? M.f("batch.bondMatrix") : nullptr);
        auto theirs = lf;
        std::sort(mine.begin(), mine.end()); std::sort(theirs.begin(), theirs.end());
        size_t off = 0; for (size_t k = 0; k < std::min(mine.size(), theirs.size()); ++k) off += mine[k] != theirs[k];
        const bool same = mine.size() == theirs.size() && off == 0;
        printf("RF3's atom frames, rf3::atomFrames against atomworks': %zu and %zu framed, %zu differ  %s\n", mine.size(), theirs.size(), off,
               same ? "PASS" : "FAIL");
        if (!same) {
          for (size_t k = 0; k < std::min(mine.size(), theirs.size()); ++k)
            if (mine[k] != theirs[k]) { printf("  token %d: ours %d %d %d, atomworks' %d %d %d\n", mine[k][0], mine[k][1], mine[k][2], mine[k][3],
                                               theirs[k][1], theirs[k][2], theirs[k][3]); if (--off == 0 || k > 20) break; }
          return 1;
        }
      }
      const auto F = rf3::frames(L, M.i("batch.refAtomNameChars"), lf);
      auto lPl50 = gauss(A * 50), lRs2 = gauss(A * 2), lPde64 = gauss((size_t)n * n * 64), lPae64 = gauss((size_t)n * n * 64);
      std::vector<double> g1(lPl50.size(), 0), g2(lPde64.size(), 0), g3(lPae64.size(), 0), g4(lRs2.size(), 0);
      const double pl = rf3::plddtLoss(L, x, xt, gm, lPl50.data(), 50, 1, g1.data());
      const double pd = rf3::pdeLoss(L, x, xt, gm, lPde64.data(), 64, 1, g2.data());
      const double pa = rf3::paeLoss(F, n, x, xt, gm, lPae64.data(), 64, 1, g3.data());
      const double rs = rf3::resolvedLoss(L, gm, lRs2.data(), 1, g4.data());
      int framed = 0; for (int t = 0; t < n; ++t) framed += F.has[t];
      printf("RF3's confidence: pLDDT %.6f PDE %.6f PAE %.6f resolved %.6f (%d of %d tokens framed)\n", pl, pd, pa, rs, framed, n);
      std::vector<double> fr((size_t)n * 5, -1);
      for (int t = 0; t < n; ++t) { fr[t * 5] = F.has[t]; for (int k = 0; k < 3; ++k) fr[t * 5 + 1 + k] = F.f[t][k]; fr[t * 5 + 4] = F.ca[t]; }
      put(out + "/rf3Frames.bin", fr);
      put(out + "/lPl50.bin", lPl50); put(out + "/lRs2.bin", lRs2); put(out + "/lPde64.bin", lPde64); put(out + "/lPae64.bin", lPae64);
      put(out + "/gPl50.bin", g1); put(out + "/gPde64.bin", g2); put(out + "/gPae64.bin", g3); put(out + "/gRs2.bin", g4);
      put(out + "/rf3Conf.bin", {pl, pd, pa, rs});
      // ...and its symmetry resolution (rf3sym.h): the prediction with the heme's two copies swapped and a symmetric
      // pair of atoms swapped in some residues, the automorphism groups those residues' (the same groups to both sides)
      of3::PermInput P;
      P.n = n; P.dense = dense; P.xt = xt; P.gm = gm;
      const int* ent = M.i("batch.features.entityId"); const int* ri = M.i("batch.features.residueIndex"); const int* nmc = M.i("batch.refAtomNameChars");
      P.ent.assign(ent, ent + n); P.asym.assign(as, as + n); P.ri.assign(ri, ri + n); P.sym.assign(n, 0);
      P.name.assign(A, "");
      for (size_t i = 0; i < A; ++i) if (L.exists[i]) for (int q = 0; q < 4; ++q) { const int ch = nmc[i * 4 + q]; if (ch > 0) P.name[i] += (char)(ch + 32); }
      const int* aat = M.i("batch.aatype");
      const std::map<int, std::vector<std::pair<std::string, std::string>>> swaps = {
        {3, {{"OD1", "OD2"}}}, {6, {{"OE1", "OE2"}}}, {13, {{"CD1", "CD2"}, {"CE1", "CE2"}}}, {18, {{"CD1", "CD2"}, {"CE1", "CE2"}}}, {1, {{"NH1", "NH2"}}}};
      std::vector<double> xs = x;
      int swapped = 0, groupsMade = 0;
      for (int t = 0; t < n; ++t) {
        if (L.atomized[t] || !swaps.count(aat[t])) continue;
        std::vector<std::string> id, alt;
        for (auto& [a1, a2] : swaps.at(aat[t])) { id.push_back(a1); id.push_back(a2); alt.push_back(a2); alt.push_back(a1); }
        bool all = true; for (auto& nm : id) { bool f = false; for (int k = 0; k < dense; ++k) f = f || P.name[(size_t)t * dense + k] == nm; all = all && f; }
        if (!all) continue;
        P.perms[{as[t], ri[t]}] = {id, alt}; ++groupsMade;
        if (t % 3 == 0) {   // (a third of them swapped in the prediction)
          auto at = [&](const std::string& nm) { for (int k = 0; k < dense; ++k) if (P.name[(size_t)t * dense + k] == nm) return (size_t)t * dense + k; return (size_t)0; };
          for (auto& [a1, a2] : swaps.at(aat[t])) { const size_t i1 = at(a1), i2 = at(a2); for (int q = 0; q < 3; ++q) std::swap(xs[i1 * 3 + q], xs[i2 * 3 + q]); }
          ++swapped;
        }
      }
      // (two pairs of interchangeable copies swapped in the prediction: the Mg ions, chains 9 and 10, and two of the
      // Na ions, 12 and 13)
      std::vector<int> c7, c8;
      for (auto [ca, cb] : std::vector<std::pair<int, int>>{{9, 10}, {12, 13}}) {
        std::vector<int> ta, tb; for (int t = 0; t < n; ++t) { if (as[t] == ca) ta.push_back(t); if (as[t] == cb) tb.push_back(t); }
        if (ta.size() != tb.size()) { fprintf(stderr, "chains %d and %d are not copies\n", ca, cb); return 1; }
        for (size_t u = 0; u < ta.size(); ++u) for (int k = 0; k < dense; ++k)
          for (int q = 0; q < 3; ++q) std::swap(xs[((size_t)ta[u] * dense + k) * 3 + q], xs[((size_t)tb[u] * dense + k) * 3 + q]);
        if (c7.empty()) { c7 = ta; c8 = tb; }
      }
      std::vector<int> keepAll(n); for (int t = 0; t < n; ++t) keepAll[t] = t;
      std::vector<double> xtR(A * 3, 0), gmR(A, 0);
      rf3sym::subunits(P, keepAll, xs, xtR, gmR);
      std::vector<double> xtS = xtR, gmS2 = gmR;
      std::vector<char> exs(A); for (size_t i = 0; i < A; ++i) exs[i] = L.exists[i];
      const auto G = rf3sym::groups(P, keepAll);
      rf3sym::residues(G, exs, xs, xtR, gmR);
      printf("RF3's symmetry: %d residue groups (%d swapped in the prediction), two pairs of ion copies swapped\n", groupsMade, swapped);
      std::vector<double> gflat;   // (each group: its permutation count, its length, then the rows)
      for (const auto& g : G) { gflat.push_back((double)g.size()); gflat.push_back((double)g[0].size()); for (const auto& row : g) for (int v : row) gflat.push_back(v); }
      put(out + "/symX.bin", xs); put(out + "/symSub.bin", xtS); put(out + "/symSubGm.bin", gmS2); put(out + "/symRes.bin", xtR); put(out + "/symResGm.bin", gmR);
      put(out + "/symGroups.bin", gflat);
      put(out + "/entity.bin", std::vector<double>(ent, ent + n));
    }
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
