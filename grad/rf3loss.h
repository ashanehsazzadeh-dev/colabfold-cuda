// RoseTTAFold3's own where its losses are not OpenFold3's (RosettaCommons foundry, models/rf3/src/rf3/loss/):
//   distogram     af3_losses.py distogram_loss: 65 classes, a distance's the number of boundaries linspace(2, 22, 64)
//                 below it (torch.bucketize), over the representative atoms (CB, CA for glycine, C4 / C2, an atomised
//                 token's own - AF3's) both resolved, the cross entropy summed over the mask and divided by its sum
//                 + 1e-4. OpenFold3 bins by the nearest of 64 centres over 2-22.
//   smooth LDDT   in of3loss.h behind DiffusionWeights::rf3Lddt / of3dev::lddtPair (a token's own pairs out, the
//                 lower token's type for the cutoff, |d - d^ + 1e-6|); the mse is OpenFold3's as it stands (aligned
//                 with the type weights, over the resolved count), as is w(sigma) and the x4
// Held to RF3's own functions by rf3_loss_reference.py on test-rf3loss's case.
#pragma once
#include <cmath>
#include <map>
#include "of3loss.h"

namespace rf3 {

template <class R> inline double distogramLoss(const of3::Layout& L, const std::vector<double>& xt, const std::vector<double>& gm,
                                               const R* logits, int K, double scale, double* g) {
  if (K != 65) { fprintf(stderr, "rf3::distogramLoss: RF3's head has 65 bins, this one %d\n", K); exit(1); }
  std::vector<int> ri; std::vector<char> ok; of3::reps(L, gm, ri, ok);
  double cnt = 0;
  for (int i = 0; i < L.n; ++i) for (int j = 0; j < L.n; ++j) cnt += ok[i] && ok[j];
  const double den = cnt + 1e-4;
  double sum = 0;
  for (int i = 0; i < L.n; ++i) for (int j = 0; j < L.n; ++j) {
    if (!ok[i] || !ok[j]) continue;
    double d2 = 0; for (int p = 0; p < 3; ++p) { const double e = xt[ri[i] * 3 + p] - xt[ri[j] * 3 + p]; d2 += e * e; }
    const double d = std::sqrt(d2);
    int bin = 0; for (int k = 0; k < 64; ++k) bin += 2.0 + 20.0 * k / 63 < d;
    const size_t ij = (size_t)i * L.n + j;
    sum += of3::crossEntropy(logits + ij * K, K, bin, scale / den, g ? g + ij * K : nullptr);
  }
  return sum / den;
}

// the start the noise is added to (atomworks' featurize_unresolved_residues.py, RF3's pipeline): an unresolved atom of
// a polymer token placed on its token's representative atom - its centre atom (CA, C1') where that is unresolved too;
// then every atom of a token with none resolved on the representative of its chain's nearest resolved token in
// sequence, a tie to the left; a chain with none resolved at 0, as the NaN it had. The resolved atoms are the truth.
inline std::vector<double> noiseStart(const of3::Layout& L, const std::vector<int>& asym, const std::vector<double>& xt,
                                      const std::vector<double>& gm) {
  const size_t A = L.atoms();
  std::vector<double> rf3Start;
  const double NaN = std::nan("");
  rf3Start.assign(A * 3, NaN);
  for (size_t i = 0; i < A; ++i) if (gm[i] > 0) for (int q = 0; q < 3; ++q) rf3Start[i * 3 + q] = xt[i * 3 + q];
  for (int t = 0; t < L.n; ++t) {
    if (L.atomized[t]) continue;
    bool any = false;
    for (int k = 0; k < L.dense; ++k) { const size_t i = (size_t)t * L.dense + k; any = any || (L.exists[i] && !(gm[i] > 0)); }
    if (!any) continue;
    const int rep = L.rep[t], cen = L.lddtRep[t];
    const int at = rep >= 0 && gm[rep] > 0 ? rep : cen;
    for (int k = 0; k < L.dense; ++k) {
      const size_t i = (size_t)t * L.dense + k;
      if (L.exists[i] && !(gm[i] > 0)) for (int q = 0; q < 3; ++q) rf3Start[i * 3 + q] = at >= 0 ? rf3Start[(size_t)at * 3 + q] : NaN;
    }
  }
  std::map<int, std::vector<int>> chains;
  for (int t = 0; t < L.n; ++t) chains[asym[t]].push_back(t);
  for (auto& [c, toks] : chains) {
    std::vector<char> res(toks.size(), 0);
    for (size_t u = 0; u < toks.size(); ++u)
      for (int k = 0; k < L.dense; ++k) { const size_t i = (size_t)toks[u] * L.dense + k; res[u] = res[u] || (L.exists[i] && gm[i] > 0); }
    std::vector<size_t> yes; for (size_t u = 0; u < toks.size(); ++u) if (res[u]) yes.push_back(u);
    if (yes.size() == toks.size() || yes.empty()) continue;
    for (size_t u = 0; u < toks.size(); ++u) {
      if (res[u]) continue;
      size_t best = yes[0];
      for (size_t y : yes) if ((y > u ? y - u : u - y) < (best > u ? best - u : u - best)) best = y;
      const int src = L.rep[toks[best]];
      for (int k = 0; k < L.dense; ++k) {
        const size_t i = (size_t)toks[u] * L.dense + k;
        if (L.exists[i]) for (int q = 0; q < 3; ++q) rf3Start[i * 3 + q] = src >= 0 ? rf3Start[(size_t)src * 3 + q] : NaN;
      }
    }
  }
  for (double& v : rf3Start) if (std::isnan(v)) v = 0;
  return rf3Start;
}

}  // namespace rf3
