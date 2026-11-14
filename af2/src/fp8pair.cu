// AlphaFold 2's unit of the pair track's e4m3 kernels (af3/src/fp8kern.cuh: gridIn8K, triIn8K with AlphaFold 2's
// biases, pairTransition8K's ReLU form) - a translation unit of its own: with these kernels in af2.cu, nvcc compiled
// their NEIGHBOURS differently (transition8K at 146 registers and 10% more instructions where it had 184 and fewer, the
// MSA attention kernels 8-16% slower on a Colab RTX PRO 6000) and the fold lost what the kernels gained. The host side
// (fp8pair.cuh, in af2.cu's unit) prepares the weights and the shared memory and calls the launchers below.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstddef>
#include "fp8pair.h"

#include "../../af3/src/fp8kern.cuh"
namespace f8p {
using namespace f8k;
template <class K> static void smemOnce(K kernel, bool& done, size_t bytes) {
  if (!done) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes); done = true; }
}
void launchGridIn8(bool pairBf16, int warps, const float* pair, const float* lnScale, const float* lnOffset, const __nv_fp8_e4m3* W8,
                   float alpha, half* out, int n, size_t q0, size_t rows, bool tr, const __nv_fp8_e4m3* Wb8, float alphaB, half* bias,
                   int heads, int stride, bool swap, const float* qb, uint8_t* kv8, uint8_t* vt8, size_t wlo, size_t whi, cudaStream_t stream) {
  const size_t smem = gridIn8Smem(warps);
  auto go = [&](auto wtag, auto ptag) {
    constexpr int WARPS = decltype(wtag)::value; using PT = typename decltype(ptag)::type;
    static thread_local bool done = false;
    smemOnce(gridIn8K<WARPS, PT>, done, smem);
    gridIn8K<WARPS, PT><<<(unsigned)((rows + 16 * WARPS - 1) / (16 * WARPS)), 32 * WARPS, smem, stream>>>(
      pair, lnScale, lnOffset, W8, alpha, out, n, q0, rows, tr, Wb8, alphaB, bias, heads, stride, swap, qb, kv8, vt8, wlo, whi);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (warps == 8) { if (pairBf16) go(std::integral_constant<int, 8>{}, BF{}); else go(std::integral_constant<int, 8>{}, FL{}); }
  else { if (pairBf16) go(std::integral_constant<int, 4>{}, BF{}); else go(std::integral_constant<int, 4>{}, FL{}); }
}
void launchTriIn8(bool pairBf16, const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const __nv_fp8_e4m3* Wt8,
                  float alpha, __nv_fp8_e4m3* a, __nv_fp8_e4m3* b, void* t2, bool t2e4m3, int n, int np, size_t cs, const float* bias, Rect rm,
                  cudaStream_t stream) {
  const size_t smem = triIn8Smem();
  auto go = [&](auto ptag, auto ttag) {
    using PT = typename decltype(ptag)::type; using T2 = typename decltype(ttag)::type;
    static thread_local bool done = false;
    smemOnce(triIn8K<PT, T2>, done, smem);
    f8k::Rect r; r.i0 = rm.i0; r.J = rm.J; r.j0 = rm.j0; r.size = rm.size; r.T = rm.T; r.ab0 = rm.ab0; r.ab1 = rm.ab1;
    triIn8K<PT, T2><<<(unsigned)((cs + 127) / 128), 128, smem, stream>>>(pair, mask, lnScale, lnOffset, Wt8, alpha, a, b, (T2*)t2, n, np, cs, bias, r);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; }; struct TH { using type = half; }; struct T8 { using type = F8; };
  if (pairBf16) { if (t2e4m3) go(BF{}, T8{}); else go(BF{}, TH{}); }
  else { if (t2e4m3) go(FL{}, T8{}); else go(FL{}, TH{}); }
}
size_t pairTransition8Smem(int wm) {
  const size_t R = (size_t)16 * wm, xs = R * 128 > 2 * R * PT8_NC ? R * 128 : 2 * R * PT8_NC, stage = (size_t)2 * PT8_NC * 128;
  const size_t ys = (size_t)2 * wm * 16 * (32 + 4) * 4;        // the residual's staging, a warp 16 rows of 32 columns
  return xs + 2 * stage > ys ? xs + 2 * stage : ys;
}
void launchPairTransition8(bool pairBf16, int wm, float* x, const float* lnScale, const float* lnOffset, const __nv_fp8_e4m3* W1t,
                           const __nv_fp8_e4m3* W2t, size_t rows, int I, const float* b1, const float* b2, float s1, float s2, cudaStream_t stream) {
  const size_t smem = pairTransition8Smem(wm);
  auto go = [&](auto wtag, auto ptag) {
    constexpr int WM = decltype(wtag)::value; using PT = typename decltype(ptag)::type;
    static thread_local bool done = false;
    smemOnce(pairTransition8K<WM, PT>, done, smem);
    pairTransition8K<WM, PT><<<(unsigned)((rows + 16 * WM - 1) / (16 * WM)), 64 * WM, smem, stream>>>(x, lnScale, lnOffset, W1t, W2t, rows, I, b1, b2, s1, s2);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (wm == 8) { if (pairBf16) go(std::integral_constant<int, 8>{}, BF{}); else go(std::integral_constant<int, 8>{}, FL{}); }
  else { if (pairBf16) go(std::integral_constant<int, 4>{}, BF{}); else go(std::integral_constant<int, 4>{}, FL{}); }
}
}  // namespace f8p
