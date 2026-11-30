// Does cuBLASLt's FP8 RELU_BIAS with a D scale compute scaleD * relu(alpha A^T B + bias)? And does the e4m3 store4
// pack element 0 in the low byte? Host reference on exact e4m3 inputs.
#include <cublasLt.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
using F8 = __nv_fp8_e4m3;
__global__ void pack4(float4 v, uint32_t* out) {
  const __nv_fp8x2_e4m3 lo(make_float2(v.x, v.y)), hi(make_float2(v.z, v.w));
  *out = (uint32_t)lo.__x | ((uint32_t)hi.__x << 16);
}
int main() {
  // store4 byte order
  uint32_t* d4; cudaMalloc(&d4, 4); pack4<<<1, 1>>>(make_float4(1.f, 2.f, 3.f, 4.f), d4); uint32_t h4; cudaMemcpy(&h4, d4, 4, cudaMemcpyDeviceToHost);
  F8 b[4]; memcpy(b, &h4, 4);
  printf("store4 bytes decode: %g %g %g %g (want 1 2 3 4)\n", (float)b[0], (float)b[1], (float)b[2], (float)b[3]);

  const int m = 64, n = 128, k = 96;
  std::mt19937 rng(1); std::normal_distribution<float> N(0.f, 1.f);
  std::vector<F8> A(k * m), B(k * n); std::vector<float> Af(k * m), Bf(k * n), bias(m);
  for (int i = 0; i < k * m; ++i) { A[i] = F8(N(rng) * 0.5f); Af[i] = (float)A[i]; }
  for (int i = 0; i < k * n; ++i) { B[i] = F8(N(rng)); Bf[i] = (float)B[i]; }
  for (int i = 0; i < m; ++i) bias[i] = (float)__float2bfloat16(N(rng) * 2.f);
  std::vector<__nv_bfloat16> biasB(m); for (int i = 0; i < m; ++i) biasB[i] = __float2bfloat16(bias[i]);
  void *dA, *dB, *dD, *dC, *dBias; float* dS;
  cudaMalloc(&dA, k * m); cudaMalloc(&dB, k * n); cudaMalloc(&dD, m * n); cudaMalloc(&dC, m * n * 2); cudaMalloc(&dBias, m * 2); cudaMalloc(&dS, 4);
  cudaMemcpy(dA, A.data(), k * m, cudaMemcpyHostToDevice); cudaMemcpy(dB, B.data(), k * n, cudaMemcpyHostToDevice);
  cudaMemcpy(dBias, biasB.data(), m * 2, cudaMemcpyHostToDevice);
  cublasLtHandle_t lt; cublasLtCreate(&lt);
  const float alpha = 0.25f;
  for (float sc : {1.f, 16.f}) {
    cudaMemcpy(dS, &sc, 4, cudaMemcpyHostToDevice);
    cublasLtMatmulDesc_t op; cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta);
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb);
    cublasLtEpilogue_t e = CUBLASLT_EPILOGUE_RELU_BIAS; cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof e);
    cudaDataType bt = CUDA_R_16BF; cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof bt);
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &dBias, sizeof dBias);
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &dS, sizeof dS);
    cublasLtMatrixLayout_t la, lb, lc, ld;
    cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, k, m, k); cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, k, n, k);
    cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, m, n, m); cublasLtMatrixLayoutCreate(&ld, CUDA_R_8F_E4M3, m, n, m);
    cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulHeuristicResult_t r; int got = 0;
    cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, ld, pref, 1, &r, &got);
    const float beta = 0.f;
    int st = cublasLtMatmul(lt, op, &alpha, dA, la, dB, lb, &beta, dC, lc, dD, ld, &r.algo, nullptr, 0, 0);
    std::vector<F8> D(m * n); cudaMemcpy(D.data(), dD, m * n, cudaMemcpyDeviceToHost);
    double errIn = 0, errOut = 0, ref2 = 0;
    for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) {
      double acc = 0; for (int q = 0; q < k; ++q) acc += Af[i * k + q] * Bf[j * k + q];
      const double inside = sc * std::max(0.0, alpha * acc + bias[i]);            // bias inside the scale
      const double outside = std::max(0.0, sc * alpha * acc + bias[i]);            // bias outside
      const double got = (float)D[j * m + i];
      errIn += (got - inside) * (got - inside); errOut += (got - outside) * (got - outside); ref2 += inside * inside;
    }
    printf("scale %g: status %d  relRMS vs scale*relu(aAB+b) %.4f   vs relu(scale*aAB+b) %.4f\n", sc, st, sqrt(errIn / ref2), sqrt(errOut / ref2));
  }
}
