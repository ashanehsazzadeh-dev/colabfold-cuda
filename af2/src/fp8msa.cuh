// The MSA16 stack's four GEMMs on the FP8 tensor cores, where the card has them (fp8Tensor: compute capability 8.9 on):
// the row and column attention's q/k/v/gate projections, and the MSA transition's two layers. The LayerNorm'd rows are
// written e4m3 as they are (an LN's output sits within e4m3's range: 2^-6 .. 448 at 3 bits of mantissa), the weights
// once at a power-of-two scale that fills the range (undone by alpha), the transition's ReLU'd intermediate e4m3 at
// MID_SCALE (the bias and alpha carry it, so no cuBLASLt output scale is relied on), and each GEMM's output what the
// next kernel reads: f16 q/k/v/gate for the flash kernel, bf16 into the MSA for the transition's second layer (beta 1,
// its bias in the epilogue). cuBLASLt's TN form, as the outer product mean's and the triangle's FP8 contractions.
//
// Emulated on an A100 first (LF_FP8_EMULATE, a build switch: the e4m3 operands widened to 16 bits for the f16 GEMMs,
// an e4m3 output rounded from f16) - the same roundings, without the speed. The earlier emulation (README, "Emulated and
// not taken") measured 5CAJ and 1TIM with their alignments 0.015-0.025 A from the f16 build, which this takes.
#pragma once
#include "fast.cuh"
#include "../../af3/src/tricontract.cuh"

#ifndef LF_FP8_EMULATE
#define LF_FP8_EMULATE 0
#endif
namespace f8m {
using F8 = __nv_fp8_e4m3;
// the activations' power-of-two scales into e4m3 (normal from 2^-6, 448 at most): a LayerNorm'd row on 5CAJ's alignment is
// 0.04-0.2 typical and 6.7 at most with 1% of it under 0.003, so x16; the transition's ReLU'd intermediate reaches 22, so x8.
// Each is undone by the next GEMM's alpha (an f16 or bf16 output) or carried by the bias (an e4m3 one)
constexpr float XN_SCALE = 16.f, MID_SCALE = 8.f;
inline bool on() {
  static const bool v = (fp8Tensor() || LF_FP8_EMULATE) && !(getenv("LOCALFOLD_FP8") && !atoi(getenv("LOCALFOLD_FP8")));
  return v;
}
__global__ void absMaxHalfK(const half* __restrict__ w, size_t n, unsigned* __restrict__ out) {
  float m = 0.f;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) m = fmaxf(m, fabsf(__half2float(w[i])));
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if ((threadIdx.x & 31) == 0) atomicMax(out, __float_as_uint(m));     // (non-negative floats order as their bits)
}
// w [in][out] (f16) -> wt [out][in] (e4m3, scaled by s): the K-contiguous operand cuBLASLt's FP8 GEMM takes
__global__ void toF8TK(const half* __restrict__ w, F8* __restrict__ wt, int in, int out, float s) {
  __shared__ float tile[32][33];
  const int i0 = blockIdx.y * 32, o0 = blockIdx.x * 32;
  for (int y = threadIdx.y; y < 32; y += 8) {
    const int i = i0 + y, o = o0 + threadIdx.x;
    tile[y][threadIdx.x] = i < in && o < out ? __half2float(w[(size_t)i * out + o]) * s : 0.f;
  }
  __syncthreads();
  for (int y = threadIdx.y; y < 32; y += 8) {
    const int o = o0 + y, i = i0 + threadIdx.x;
    if (o < out && i < in) wt[(size_t)o * in + i] = F8(tile[threadIdx.x][y]);
  }
}
// (emulation: an e4m3 [out][in] weight back to a 16-bit [in][out] one, the scale undone - the rounding kept)
template <class T> __global__ void f8TBackK(const F8* __restrict__ wt, T* __restrict__ w, int in, int out, float inv) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)in * out) return;
  const int i = (int)(t / out), o = (int)(t % out);
  const float v = (float)wt[(size_t)o * in + i] * inv;
  if constexpr (std::is_same_v<T, half>) w[t] = __float2half(v); else w[t] = __float2bfloat16(v);
}
template <class T> __global__ void f8ToK(const F8* __restrict__ x, T* __restrict__ y, size_t n, float s) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  if constexpr (std::is_same_v<T, half>) y[t] = __float2half((float)x[t] * s); else y[t] = __float2bfloat16((float)x[t] * s);
}
__global__ void halfToF8K(const half* __restrict__ x, F8* __restrict__ y, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = F8(__half2float(x[t]));
}
__global__ void bf16ToF8K(const __nv_bfloat16* __restrict__ x, F8* __restrict__ y, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = F8(__bfloat162float(x[t]));
}
__global__ void scaleBiasK(const float* __restrict__ b, float* __restrict__ out, int n, float s) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) out[t] = b[t] * s;
}
struct W { const F8* wt = nullptr; float inv = 1.f; const half* w16h = nullptr; const __nv_bfloat16* w16b = nullptr; };
// a weight [in][out] (f16, the --fast re-laid one) as e4m3 [out][in] at a power-of-two scale, once a weight
inline const W& weight(const half* w, int in, int out) {
  static LF_TLS std::map<const half*, W> cache;
  auto it = cache.find(w);
  if (it != cache.end()) return it->second;
  unsigned* dm = scratch<unsigned>("f8.absmax", 1);
  CK(cudaMemsetAsync(dm, 0, 4, STREAM));
  absMaxHalfK<<<256, 256, 0, STREAM>>>(w, (size_t)in * out, dm);
  unsigned hm = 0;
  CK(cudaMemcpyAsync(&hm, dm, 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));         // (once a weight, in the warm-up or the first pass - never inside a capture)
  float mx; memcpy(&mx, &hm, 4);
  int k = 0;
  if (mx > 0.f) { while (mx * ldexpf(1.f, k + 1) <= 448.f) ++k; while (mx * ldexpf(1.f, k) > 448.f) --k; }
  W r; r.inv = ldexpf(1.f, -k);
  F8* wt = wpool<F8>((size_t)in * out);
  dim3 g((out + 31) / 32, (in + 31) / 32), b(32, 8);
  toF8TK<<<g, b, 0, STREAM>>>(w, wt, in, out, ldexpf(1.f, k));
  r.wt = wt;
  if (LF_FP8_EMULATE || !fp8Tensor()) {
    half* wh = wpool<half>((size_t)in * out); __nv_bfloat16* wb = wpool<__nv_bfloat16>((size_t)in * out);
    f8TBackK<half><<<blocks((size_t)in * out), 256, 0, STREAM>>>(wt, wh, in, out, r.inv);
    f8TBackK<__nv_bfloat16><<<blocks((size_t)in * out), 256, 0, STREAM>>>(wt, wb, in, out, r.inv);
    r.w16h = wh; r.w16b = wb;
  }
  return cache[w] = r;
}
inline const float* scaledBias(const float* b, int n, float s) {
  if (s == 1.f) return b;
  static LF_TLS std::map<std::pair<const float*, float>, float*> cache;
  auto it = cache.find({b, s});
  if (it != cache.end()) return it->second;
  float* out = wpool<float>(n);
  scaleBiasK<<<blocks(n), 256, 0, STREAM>>>(b, out, n, s);
  return cache[{b, s}] = out;
}
// Y[rows, out] (f16, bf16 or e4m3) = alpha X8[rows, in] W^T (+ bias) (ReLU) (+ beta Y); alpha the X's scale undone
// (the weight's is undone here)
inline void gemm(const F8* X, const W& w, void* Y, cudaDataType yt, size_t rows, int in, int out, const float* biasF,
                 bool relu, float beta, float alpha = 1.f) {
  if (LF_FP8_EMULATE || !fp8Tensor()) {     // (the 16-bit GEMM on the e4m3-rounded operands, X's scale undone as it widens;
                                           // the widened weight already carries its own scale undone)
    if (yt == CUDA_R_16BF) {
      __nv_bfloat16* xb = scratch<__nv_bfloat16>("f8.emx", rows * in);
      f8ToK<__nv_bfloat16><<<blocks(rows * in), 256, 0, STREAM>>>(X, xb, rows * in, alpha);
      ltGemm(xb, w.w16b, Y, false, rows, in, out, biasF, relu, beta, 0, 0, true);
      return;
    }
    half* xh = scratch<half>("f8.emx", rows * in);
    f8ToK<half><<<blocks(rows * in), 256, 0, STREAM>>>(X, xh, rows * in, alpha);
    if (yt == CUDA_R_16F) { ltGemm(xh, w.w16h, Y, true, rows, in, out, biasF, relu, beta, 0, 0, false); return; }
    half* yh = scratch<half>("f8.emy", rows * out);
    ltGemm(xh, w.w16h, yh, true, rows, in, out, biasF, relu, 0.f, 0, 0, false);
    halfToF8K<<<blocks(rows * out), 256, 0, STREAM>>>(yh, (F8*)Y, rows * out);
    return;
  }
  static LF_TLS bool noF8Out = false;
  if (yt == CUDA_R_8F_E4M3 && noF8Out) {
    __nv_bfloat16* y16 = scratch<__nv_bfloat16>("f8.y16", rows * out);
    gemm(X, w, y16, CUDA_R_16BF, rows, in, out, biasF, relu, 0.f, alpha);
    bf16ToF8K<<<blocks(rows * out), 256, 0, STREAM>>>(y16, (F8*)Y, rows * out);
    return;
  }
  alpha *= w.inv;
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc, ld; cublasLtMatmulAlgo_t algo; size_t ws; };
  static LF_TLS cublasLtHandle_t lt = nullptr;
  static LF_TLS std::map<std::tuple<size_t, int, int, int, int, bool>, Plan> plans;
  if (!lt) CB(cublasLtCreate(&lt));
  const int epi = biasF ? (relu ? 2 : 1) : (relu ? 3 : 0);
  const cudaDataType bt = yt == CUDA_R_16F ? CUDA_R_16F : CUDA_R_16BF;
  const void* bias = !biasF ? nullptr : yt == CUDA_R_16F ? biasFor(biasF, out, true) : biasForBf16(biasF, out);
  auto key = std::make_tuple(rows, in, out, (int)yt, epi, beta != 0.f);
  auto it = plans.find(key);
  if (it == plans.end()) {
    Plan pl{};
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    const int8_t fast = 1;      // (Hopper's fast accumulation; elsewhere ignored)
    cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof(fast));
    cublasLtEpilogue_t e = epi == 1 ? CUBLASLT_EPILOGUE_BIAS : epi == 2 ? CUBLASLT_EPILOGUE_RELU_BIAS
                         : epi == 3 ? CUBLASLT_EPILOGUE_RELU : CUBLASLT_EPILOGUE_DEFAULT;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e)));
    if (bias) {
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof(bt)));
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    }
    // col-major: C^T (out x rows) = W^T (out x in) X^T (in x rows); A stored (in x out) K-contiguous = wt [out][in]
    CB(cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_8F_E4M3, in, out, in));
    CB(cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_8F_E4M3, in, (uint64_t)rows, in));
    // (an e4m3 output: C is a 16-bit layout over the same memory - never read at beta 0 - and D the e4m3 one)
    CB(cublasLtMatrixLayoutCreate(&pl.lc, yt == CUDA_R_8F_E4M3 ? CUDA_R_16BF : yt, out, (uint64_t)rows, out));
    CB(cublasLtMatrixLayoutCreate(&pl.ld, yt, out, (uint64_t)rows, out));
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    cublasLtMatmulHeuristicResult_t res[4]; int got = 0;
    for (size_t ws : { (size_t)0, (size_t)32 << 20 }) {
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      if (cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.ld, pref, 4, res, &got) == CUBLAS_STATUS_SUCCESS && got) {
        pl.algo = res[0].algo; pl.ws = res[0].workspaceSize; break;
      }
    }
    CB(cublasLtMatmulPreferenceDestroy(pref));
    if (!got) {
      if (yt == CUDA_R_8F_E4M3) {      // (this cuBLASLt has no such form: bf16 out, converted - a pass more, said once)
        static LF_TLS bool said = false;
        if (!said) { fprintf(stderr, "af2: cuBLASLt has no FP8 GEMM with an e4m3 output here; its bf16 output converted\n"); said = true; }
        __nv_bfloat16* y16 = scratch<__nv_bfloat16>("f8.y16", rows * out);
        gemm(X, w, y16, CUDA_R_16BF, rows, in, out, biasF, relu, 0.f, alpha / w.inv);   // (alpha carries w.inv here)
        bf16ToF8K<<<blocks(rows * out), 256, 0, STREAM>>>(y16, (F8*)Y, rows * out);
        cublasLtMatmulDescDestroy(pl.op); cublasLtMatrixLayoutDestroy(pl.la); cublasLtMatrixLayoutDestroy(pl.lb);
        cublasLtMatrixLayoutDestroy(pl.lc); cublasLtMatrixLayoutDestroy(pl.ld);
        return;
      }
      fprintf(stderr, "no cuBLASLt FP8 algorithm for the MSA GEMM %zu x %d x %d (output type %d, epilogue %d, beta %g)\n",
              rows, in, out, (int)yt, epi, beta);
      exit(1);
    }
    it = plans.emplace(key, pl).first;
  }
  const Plan& pl = it->second;
  if (bias) CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
  void* ws = pl.ws ? scratch<unsigned char>("f8.ws", pl.ws) : nullptr;
  if (cublasStatus_t st = cublasLtMatmul(lt, pl.op, &alpha, w.wt, pl.la, X, pl.lb, &beta, Y, pl.lc, Y, pl.ld, &pl.algo, ws, pl.ws, STREAM);
      st != CUBLAS_STATUS_SUCCESS) {
    if (yt == CUDA_R_8F_E4M3) {      // (offered by the heuristic and refused by the matmul - an RTX PRO 6000, status 7: the bf16 route)
      static LF_TLS bool said = false;
      if (!said) { fprintf(stderr, "af2: cuBLASLt refused the FP8 GEMM with an e4m3 output (%d); its bf16 output converted\n", (int)st); said = true; }
      noF8Out = true;
      __nv_bfloat16* y16 = scratch<__nv_bfloat16>("f8.y16", rows * out);
      gemm(X, w, y16, CUDA_R_16BF, rows, in, out, biasF, relu, 0.f, alpha / w.inv);
      bf16ToF8K<<<blocks(rows * out), 256, 0, STREAM>>>(y16, (F8*)Y, rows * out);
      return;
    }
    fprintf(stderr, "cuBLASLt FP8 %d: the MSA GEMM %zu x %d x %d (output type %d, epilogue %d, beta %g)\n", (int)st, rows, in, out, (int)yt, epi, beta);
    exit(1);
  }
}
}  // namespace f8m
