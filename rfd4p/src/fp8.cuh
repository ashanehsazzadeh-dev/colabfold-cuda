// The pair transition on the FP8 tensor cores (a card with FP8 tensor instructions, --fast): up, ReLU, down and the
// residual as two cuBLASLt calls where the f16 path was two GEMMs and two passes over [pairs, 768] and [pairs, 384].
//
//   h8 = e4m3( 16 relu(invS1 * norm8 W1q^T + b1) )     the bias and ReLU in the epilogue, h written once and e4m3
//   z  = z + invS2 / 16 * h8 W2q^T + b2                     accumulated in place (beta 1, C = D = z) where every pair is live
//
// norm8 is the pair transition's LayerNorm written e4m3 by whatever produced it (the second triangle's gated add, or
// layerNormIn on a short chain) - unscaled, as the triangle's FP8 operands are: a LayerNorm's output sits well inside
// e4m3's range. Each weight is held e4m3 [out][in] (the TN layout an FP8 GEMM takes) at a per-tensor scale 448 /
// max|W|, undone through alpha; h at H_SCALE (LOCALFOLD_RFD4_FP8_AMAX=1 prints each call's max|h|, unscaled). Where a pair is masked the residual cannot be accumulated blindly, so the down projection
// writes f16 and a masked add follows. An approximation; LOCALFOLD_RFD4_FP8=0 keeps the f16 transition.
#pragma once
#include <cublasLt.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <map>
#include <tuple>

namespace rfd4p {
using F8 = __nv_fp8_e4m3;

// Every pair live (the token mask all ones) - set once a design, read by the transition's in-place residual.
inline bool PAIRS_ALL_LIVE = false;

// The triangle's three projections (the fused a/b/gate one, the long form's separate gate, linear_z) on FP8, reading
// the LayerNorms in front of them written e4m3. LOCALFOLD_RFD4_TRI_FP8=0 keeps them f16.
inline bool triangleFp8() {
  static const bool on = fp8Tensor() && (!getenv("LOCALFOLD_RFD4_TRI_FP8") || atoi(getenv("LOCALFOLD_RFD4_TRI_FP8")) != 0);
  return on;
}
inline bool transitionFp8() {
  static const bool on = fp8Tensor() && (!getenv("LOCALFOLD_RFD4_FP8") || atoi(getenv("LOCALFOLD_RFD4_FP8")) != 0);
  return on;
}

// D (m x n, column-major, ld m) = epi(alpha * A^T B + beta * C + bias); A k x m and B k x n e4m3 (ld k); C typed `ct`
// (ld m), a separate buffer from D unless their types agree. A plan a shape, cached.
inline void lt8(int m, int n, int k, float alpha, const F8* A, const F8* B, float beta, const void* C, cudaDataType ct,
                void* D, cudaDataType dt, cublasLtEpilogue_t epi, const void* bias, cudaDataType bt, float* amaxD = nullptr,
                float dScale = 1.f) {
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc, ld; cublasLtMatmulAlgo_t algo; size_t ws; };
  static cublasLtHandle_t lt = nullptr;
  static std::map<std::tuple<int, int, int, int, int, int, int, bool>, Plan> plans;
  static std::map<float, float*> scales;     // (a D scale lives on the device: one a value)
  if (!lt) CB(cublasLtCreate(&lt));
  float*& sc = scales[dScale];
  if (!sc) {
    CK(cudaMalloc(&sc, sizeof(float)));
    CK(cudaMemcpy(sc, &dScale, sizeof dScale, cudaMemcpyHostToDevice));
  }
  const auto key = std::make_tuple(m, n, k, (int)ct, (int)dt, (int)epi, (int)bt, beta != 0.f);
  auto it = plans.find(key);
  if (it == plans.end()) {
    Plan pl{};
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof epi));
    if (bias) CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof bt));
    CB(cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_8F_E4M3, k, m, k));
    CB(cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_8F_E4M3, k, n, k));
    CB(cublasLtMatrixLayoutCreate(&pl.lc, ct, m, n, m));
    CB(cublasLtMatrixLayoutCreate(&pl.ld, dt, m, n, m));
    cublasLtMatmulPreference_t pref;
    CB(cublasLtMatmulPreferenceCreate(&pref));
    cublasLtMatmulHeuristicResult_t res[4];
    int got = 0;
    for (size_t ws : {(size_t)0, (size_t)32 << 20}) {
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws));
      if (cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.ld, pref, 4, res, &got) == CUBLAS_STATUS_SUCCESS && got) {
        pl.algo = res[0].algo;
        pl.ws = res[0].workspaceSize;
        break;
      }
    }
    CB(cublasLtMatmulPreferenceDestroy(pref));
    if (!got) { fprintf(stderr, "rfd4p: no cuBLASLt FP8 algorithm for %d x %d x %d\n", m, n, k); exit(1); }
    it = plans.emplace(key, pl).first;
  }
  Plan& pl = it->second;
  if (bias) CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof bias));
  if (dt == CUDA_R_8F_E4M3) {
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &sc, sizeof sc));
    void* am = amaxD;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, &am, sizeof am));
  }
  void* ws = pl.ws ? scratch<unsigned char>("rfd4p.lt8.ws", pl.ws) : nullptr;
  CB(cublasLtMatmul(lt, pl.op, &alpha, A, pl.la, B, pl.lb, &beta, C, pl.lc, D, pl.ld, &pl.algo, ws, pl.ws, STREAM));
}

// A weight [out][in] (f32 on the device) held e4m3 at 448 / max|W|; its bias as `T`. Made once a name.
struct W8 { const F8* w; float invS; };
inline W8 weight8(const std::string& name) {
  static std::map<std::string, W8> cache;
  auto it = cache.find(name);
  if (it != cache.end()) return it->second;
  const size_t n = lenW(name);
  std::vector<float> h(n);
  CK(cudaMemcpy(h.data(), W(name), n * sizeof(float), cudaMemcpyDeviceToHost));
  float amax = 0.f;
  for (float v : h) amax = std::max(amax, std::fabs(v));
  const float s = amax > 0.f ? 448.f / amax : 1.f;
  std::vector<F8> q(n);
  for (size_t i = 0; i < n; ++i) q[i] = F8(h[i] * s);
  F8* d;
  CK(cudaMalloc(&d, n));
  CK(cudaMemcpy(d, q.data(), n, cudaMemcpyHostToDevice));
  return cache.emplace(name, W8{d, 1.f / s}).first->second;
}
template <class T>
inline const T* biasAs(const std::string& name) {
  static std::map<std::string, const T*> cache;
  auto it = cache.find(name);
  if (it != cache.end()) return it->second;
  const size_t n = lenW(name);
  std::vector<float> h(n);
  CK(cudaMemcpy(h.data(), W(name), n * sizeof(float), cudaMemcpyDeviceToHost));
  std::vector<T> q(n);
  for (size_t i = 0; i < n; ++i) q[i] = (T)h[i];
  T* d;
  CK(cudaMalloc(&d, n * sizeof(T)));
  CK(cudaMemcpy(d, q.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  return cache.emplace(name, d).first->second;
}

// Y[rows][out] (f16) = X8[rows][in] W[out][in]^T, X8 e4m3 - `linear` on FP8 (W held e4m3 a name: weight8)
inline void linear8(const F8* X8, half* Y, size_t rows, int in, int out, const std::string& w) {
  const W8 q = weight8(w);
  lt8(out, (int)rows, in, q.invS, q.w, X8, 0.f, Y, CUDA_R_16F, Y, CUDA_R_16F, CUBLASLT_EPILOGUE_DEFAULT, nullptr, CUDA_R_16F);
}
// Y[out][rows] (f16, channel-major) = the same product written as planes - `linearPlanes` on FP8
inline void linearPlanes8(const F8* X8, half* Y, size_t rows, int in, int out, const std::string& w) {
  const W8 q = weight8(w);
  lt8((int)rows, out, in, q.invS, X8, q.w, 0.f, Y, CUDA_R_16F, Y, CUDA_R_16F, CUBLASLT_EPILOGUE_DEFAULT, nullptr, CUDA_R_16F);
}

// `z += o` on the live pairs, o f16 with its bias already added - the masked residual.
__global__ void maskedAddHK(const __half2* __restrict__ o, const float* __restrict__ pairMask, __half2* __restrict__ z,
                            size_t rows, int C2) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * (size_t)C2) return;
  if (pairMask && pairMask[i / C2] == 0.f) return;
  const float2 a = __half22float2(z[i]), b = __half22float2(o[i]);
  z[i] = __floats2half2_rn(a.x + b.x, a.y + b.y);
}

// h is stored at 16x: relu(...) of a normed row measured at most 5.6 over a 256-token generation (every layer, every
// step), so 16 keeps it clear of e4m3's subnormals (below 2^-6) with 5x headroom under 448. A power of two: exact.
constexpr float H_SCALE = 16.f;
// The whole transition, from norm8 [rows][P] e4m3 into z [rows][P] f16.
// (`w1`..`b2`: the four tensors' resolved names - the trunk's wn())
inline void transitionFp8Run(const F8* norm8, half* z, const float* pairMask, size_t rows, int P, int hidden,
                             const std::string& tr, const std::string& w1n, const std::string& b1n,
                             const std::string& w2n, const std::string& b2n) {
  const W8 w1 = weight8(w1n), w2 = weight8(w2n);
  F8* h8 = scratch<F8>("rfd4p.pu.h8", rows * (size_t)hidden);
  half* cDummy = scratch<half>("rfd4p.pu.h8c", 8);     // (an e4m3 D's C must be its own buffer; beta 0 never reads it)
  static const bool amax = getenv("LOCALFOLD_RFD4_FP8_AMAX") != nullptr;
  float* am = amax ? scratch<float>("rfd4p.pu.amax", 1) : nullptr;
  if (am) CK(cudaMemsetAsync(am, 0, sizeof(float), STREAM));
  lt8(hidden, (int)rows, P, w1.invS, w1.w, norm8, 0.f, cDummy, CUDA_R_16BF, h8, CUDA_R_8F_E4M3,
      CUBLASLT_EPILOGUE_RELU_BIAS, biasAs<__nv_bfloat16>(b1n), CUDA_R_16BF, am, H_SCALE);
  if (am) {
    float v = 0.f;
    CK(cudaMemcpyAsync(&v, am, sizeof v, cudaMemcpyDeviceToHost, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    fprintf(stderr, "rfd4p fp8: %s max|h| %.3f\n", tr.c_str(), v);      // (cuBLASLt's amax: before the D scale)
  }
  const half* b2 = biasAs<half>(b2n);
  if (PAIRS_ALL_LIVE) {
    lt8(P, (int)rows, hidden, w2.invS / H_SCALE, w2.w, h8, 1.f, z, CUDA_R_16F, z, CUDA_R_16F, CUBLASLT_EPILOGUE_BIAS, b2, CUDA_R_16F);
  } else {
    half* o = scratch<half>("rfd4p.pu.o16", rows * (size_t)P);
    lt8(P, (int)rows, hidden, w2.invS / H_SCALE, w2.w, h8, 0.f, o, CUDA_R_16F, o, CUDA_R_16F, CUBLASLT_EPILOGUE_BIAS, b2, CUDA_R_16F);
    maskedAddHK<<<blocks(rows * (size_t)(P >> 1)), 256, 0, STREAM>>>((const __half2*)o, pairMask, (__half2*)z, rows, P >> 1);
  }
}
}  // namespace rfd4p
