// Boltz-2's ContactConditioning for training (src/boltz/model/modules/trunkv2.py: z_init += contact_conditioning(feats),
// after the token-bond and bond-type terms; the confidence module carries a second copy, confidence_module.
// contact_conditioning, added to its z the same way). Per token pair, from the class and threshold boltz2contact.h's
// sampler makes:
//   UNSPECIFIED (0)  encoding_unspecified                       [C]
//   UNSELECTED  (1)  encoding_unselected                        [C]
//   2, 3, 4 (and a padded pair, class -1: Boltz's pad_dim one-hot of zeros)
//                    encoder([onehot(cls)[2:5], t, cos(2 pi (w t + b))]) - t = (threshold - cutoffMin) / (cutoffMax -
//                    cutoffMin), w and b FourierEmbedding's proj (requires_grad off in Boltz: loaded, never stepped),
//                    encoder a Linear(C + 4 -> C) with its bias
// (Boltz writes it as encoder(...) * (1 - oh0 - oh1) + u oh0 + s oh1 over every pair; a one-hot makes it the select.)
// The weights are held in Boltz's own layouts - encoder.weight [C, C + 4] out x in - so boltz2source.cuh maps each as a
// copy. Forward ADDS into a pair tensor [n*n, C]; backward ADDS the trainable parameters' gradients (the class and
// threshold are data: no input gradient). Held by test-boltz2contact: a float64 gradcheck, and the forward against
// Boltz's own module on the checkpoint's weights (boltz2_contact_oracle.py).
#pragma once
#include <string>
#include <vector>
#include "core.cuh"
#include "boltz2contact.h"

namespace grad {

struct ContactConditioning {
  int C = 128;
  double cutoffMin = 4.0, cutoffMax = 20.0;   // boltz2.py's conditioning_cutoff_min / _max (the checkpoint's hparams)
  Param unspecified, unselected, W, b;        // trainable: [C], [C], [C, C + 4], [C]
  Param fw, fb;                               // FourierEmbedding.proj weight [C, 1] and bias [C]: frozen
  int in() const { return C + 4; }
};
// every tensor by its Boltz name under `prefix` ("contact_conditioning." for the trunk's, "confidence_module.
// contact_conditioning." for the confidence head's); `trainable` false for the two Fourier tensors
template <class F> void forEachParam(ContactConditioning& m, const std::string& prefix, F&& f) {
  f(prefix + "encoding_unspecified", m.unspecified, (size_t)m.C, true);
  f(prefix + "encoding_unselected", m.unselected, (size_t)m.C, true);
  f(prefix + "encoder.weight", m.W, (size_t)m.C * m.in(), true);
  f(prefix + "encoder.bias", m.b, (size_t)m.C, true);
  f(prefix + "fourier_embedding.proj.weight", m.fw, (size_t)m.C, false);
  f(prefix + "fourier_embedding.proj.bias", m.fb, (size_t)m.C, false);
}
inline void alloc(ContactConditioning& m, const std::string& prefix, Params* ps = nullptr) {
  forEachParam(m, prefix, [&](const std::string& name, Param& p, size_t n, bool trainable) {
    allocParam(p, name, n);
    if (&p == &m.W) p.fanIn = m.in();
    if (ps && trainable) ps->add(p);
  });
}

// One example's conditioning on the device: the class per pair, its threshold, the class masks and the pairs the
// encoder covers (class < 0 or >= 2). Buffers grow and are kept, so one instance serves every step.
struct ContactInput {
  int n = 0, m = 0;
  int *cls = nullptr, *sel = nullptr;
  float* thr = nullptr;
  real *mask0 = nullptr, *mask1 = nullptr, *ones = nullptr;
  size_t cap = 0;
  void upload(const b2contact::Conditioning& c) {
    n = c.n;
    const size_t nn = (size_t)n * n;
    if (nn > cap) {
      for (void* p : {(void*)cls, (void*)sel, (void*)thr, (void*)mask0, (void*)mask1, (void*)ones}) if (p) GK(cudaFree(p));
      cap = nn;
      GK(cudaMalloc(&cls, nn * 4)); GK(cudaMalloc(&sel, nn * 4)); GK(cudaMalloc(&thr, nn * 4));
      GK(cudaMalloc(&mask0, nn * sizeof(real))); GK(cudaMalloc(&mask1, nn * sizeof(real))); GK(cudaMalloc(&ones, nn * sizeof(real)));
      std::vector<real> one(nn, (real)1);
      GK(cudaMemcpy(ones, one.data(), nn * sizeof(real), cudaMemcpyHostToDevice));
    }
    std::vector<int> s; std::vector<real> m0(nn), m1(nn);
    for (size_t p = 0; p < nn; ++p) {
      const int k = c.cls[p];
      m0[p] = k == b2contact::UNSPECIFIED; m1[p] = k == b2contact::UNSELECTED;
      if (k < 0 || k >= 2) s.push_back((int)p);
    }
    m = (int)s.size();
    GK(cudaMemcpyAsync(cls, c.cls.data(), nn * 4, cudaMemcpyHostToDevice, STREAM));
    GK(cudaMemcpyAsync(thr, c.thr.data(), nn * 4, cudaMemcpyHostToDevice, STREAM));
    GK(cudaMemcpyAsync(mask0, m0.data(), nn * sizeof(real), cudaMemcpyHostToDevice, STREAM));
    GK(cudaMemcpyAsync(mask1, m1.data(), nn * sizeof(real), cudaMemcpyHostToDevice, STREAM));
    if (m) GK(cudaMemcpyAsync(sel, s.data(), (size_t)m * 4, cudaMemcpyHostToDevice, STREAM));
    GK(cudaStreamSynchronize(STREAM));   // (the host vectors go out of scope)
  }
};

__global__ void contactClassK(real* pair, const int* cls, const real* u, const real* s, size_t nn, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nn * C) return;
  const int k = cls[t / C], c = (int)(t % C);
  if (k == 0) pair[t] += u[c];
  else if (k == 1) pair[t] += s[c];
}
// the encoder's input for the covered pairs: [onehot(cls)[2:5], t, cos(2 pi (w t + b))] (Boltz in float32: (thr - min)
// / (max - min), then 2*pi (a python float) times the projection, then cos)
__global__ void contactFeatK(real* feat, const int* sel, const int* cls, const float* thr, const real* fw, const real* fb,
                             int m, int C, real lo, real span) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int W = C + 4;
  if (t >= (size_t)m * W) return;
  const int r = (int)(t / W), j = (int)(t % W), p = sel[r], k = cls[p];
  const real tn = ((real)thr[p] - lo) / span;
  real v;
  if (j < 3) v = k == j + 2 ? (real)1 : (real)0;
  else if (j == 3) v = tn;
  else v = cos((real)6.283185307179586 * (tn * fw[j - 4] + fb[j - 4]));
  feat[t] = v;
}
__global__ void contactScatterK(real* pair, const real* y, const real* bias, const int* sel, int m, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)m * C) return;
  const int r = (int)(t / C), c = (int)(t % C);
  pair[(size_t)sel[r] * C + c] += y[t] + bias[c];
}
__global__ void contactGatherK(real* d, const real* dpair, const int* sel, int m, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)m * C) return;
  d[t] = dpair[(size_t)sel[t / C] * C + t % C];
}

inline real* contactFeatures(const ContactConditioning& e, const ContactInput& in) {
  real* feat = ARENA.get((size_t)in.m * e.in());
  contactFeatK<<<blocks((size_t)in.m * e.in()), 256, 0, STREAM>>>(feat, in.sel, in.cls, in.thr, e.fw.w, e.fb.w, in.m, e.C,
      (real)e.cutoffMin, (real)(e.cutoffMax - e.cutoffMin));
  return feat;
}
// pair [n*n, C] += the conditioning (z_init's last term)
inline void contactForward(const ContactConditioning& e, const ContactInput& in, real* pair) {
  const size_t nn = (size_t)in.n * in.n;
  contactClassK<<<blocks(nn * e.C), 256, 0, STREAM>>>(pair, in.cls, e.unspecified.w, e.unselected.w, nn, e.C);
  if (!in.m) return;
  Scratch sc;
  real* feat = contactFeatures(e, in);
  real* y = ARENA.get((size_t)in.m * e.C);
  mmBT(feat, e.W.w, y, in.m, e.C, e.in());                 // y[m, C] = feat[m, C+4] W[C, C+4]^T
  contactScatterK<<<blocks((size_t)in.m * e.C), 256, 0, STREAM>>>(pair, y, e.b.w, in.sel, in.m, e.C);
}
// the parameters' gradients (added) from dpair [n*n, C], the gradient at z_init
inline void contactBackward(ContactConditioning& e, const ContactInput& in, const real* dpair) {
  const size_t nn = (size_t)in.n * in.n;
  mmAT(in.mask0, dpair, e.unspecified.g, (int)nn, 1, e.C);   // du[1, C] += mask0^T dpair
  mmAT(in.mask1, dpair, e.unselected.g, (int)nn, 1, e.C);
  if (!in.m) return;
  Scratch sc;
  real* feat = contactFeatures(e, in);
  real* d = ARENA.get((size_t)in.m * e.C);
  contactGatherK<<<blocks((size_t)in.m * e.C), 256, 0, STREAM>>>(d, dpair, in.sel, in.m, e.C);
  mmAT(d, feat, e.W.g, in.m, e.C, e.in());                 // dW[C, C+4] += d^T feat
  mmAT(in.ones, d, e.b.g, in.m, 1, e.C);                   // db[C] += sum of d's rows
}

}  // namespace grad
