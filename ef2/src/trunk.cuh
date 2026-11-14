// z_init, the recycle and the 24-block pair trunk, and the distogram (webgpu/esmfold2/fold.js and
// cpu/esmfold2/pair-features.js are the reading):
//
//   z_init = z_init_1(s)[i] + z_init_2(s)[j] + rel_pos + token_bonds + lm_z
//   z = 0;  num_loops + 1 times:  z = z_init + Linear(LN(z));  z = trunk(z)
//   trunk block: z += triangle out(z); z += triangle in(z); z += transition(z)      (no biases anywhere)
//   distogram = (z + z^T) @ W + b
// The trunk is AF3's pairformer block with its grid attentions and single track removed, and the
// bundle carries it in AF3's shapes: a triangle's projection and gate interleave a and b per channel,
// the transition's widening is [gate | value].
#pragma once
#include "fused256.cuh"

// relative position bins (residue 66, token 66, same entity 1, chain 6 = 139), one-hot rows summed;
// computed where it is read (z_init, the diffusion's conditioning, the confidence head), never stored
struct RelIdx { const int *ri, *asym, *sym, *ent, *ti; const float* Wt; };
// token_bonds as each row's bonded columns: the input's [T, T] is nearly all zeros and stays on the host (Model::hostOnly)
// - 1.1 GB a GPU at 16,549 tokens. Built per fold (buildBonds), read through bondAt
struct Bonds { const int* start; const int* col; const float* val; };
inline Bonds BONDS{};
__device__ __forceinline__ float bondAt(const Bonds& b, int i, int j) {
  for (int k = b.start[i]; k < b.start[i + 1]; ++k) if (b.col[k] == j) return b.val[k];
  return 0.f;
}
inline void buildBonds(int T) {
  static int* start = nullptr; static int* col = nullptr; static float* val = nullptr;
  for (void* p : { (void*)start, (void*)col, (void*)val }) if (p) CK(cudaFree(p));
  const float* d = M.f("token_bonds");
  std::vector<int> s(T + 1, 0), c; std::vector<float> v;
  for (int i = 0; i < T; ++i) {
    for (int j = 0; j < T; ++j) if (d[(size_t)i * T + j] != 0.f) { c.push_back(j); v.push_back(d[(size_t)i * T + j]); }
    s[i + 1] = (int)c.size();
  }
  CK(cudaMalloc(&start, s.size() * 4)); CK(cudaMalloc(&col, std::max<size_t>(c.size(), 1) * 4)); CK(cudaMalloc(&val, std::max<size_t>(v.size(), 1) * 4));
  CK(cudaMemcpy(start, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
  if (!c.empty()) { CK(cudaMemcpy(col, c.data(), c.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(val, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); }
  BONDS = { start, col, val };
}
inline RelIdx relIdx() {
  return {Idev("residue_index"), Idev("asym_id"), Idev("sym_id"), Idev("entity_id"), Idev("token_index"), F("featuriser/relPos")};
}
__device__ __forceinline__ float relPosAt(const RelIdx& r, int i, int j, int c, int C) {
  const int rb = 32, cb = 2;
  auto clip = [](int v, int hi) { return v < 0 ? 0 : v > hi ? hi : v; };
  bool sameChain = r.asym[i] == r.asym[j], sameRes = r.ri[i] == r.ri[j];
  int b0 = sameChain ? clip(r.ri[i] - r.ri[j] + rb, 2 * rb) : 2 * rb + 1;
  int b1 = sameChain && sameRes ? clip(r.ti[i] - r.ti[j] + rb, 2 * rb) : 2 * rb + 1;
  int b3 = sameChain ? 2 * cb + 1 : clip(r.sym[i] - r.sym[j] + cb, 2 * cb);
  const int w = 2 * rb + 2;
  float v = r.Wt[(size_t)b0 * C + c] + r.Wt[(size_t)(w + b1) * C + c] + r.Wt[(size_t)(2 * w + 1 + b3) * C + c];
  if (r.ent[i] == r.ent[j]) v += r.Wt[(size_t)(2 * w) * C + c];
  return v;
}
__global__ void relPosK(RelIdx r, float* out, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;   // one thread per (pair, channel)
  if (t >= (size_t)T * T * C) return;
  int c = (int)(t % C); size_t ij = t / C;
  out[t] = relPosAt(r, (int)(ij / T), (int)(ij % T), c, C);
}
// z_init = rows[i] + cols[j] + relpos + bonds * w_bond + lm_z
__global__ void zInitK(const float* rows, const float* cols, RelIdx rel, Bonds bonds, const float* wBond,
                       const float* lmZ, float* z, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / T), j = (int)(ij % T);
  z[t] = rows[(size_t)i * C + c] + cols[(size_t)j * C + c] + relPosAt(rel, i, j, c, C) + bondAt(bonds, i, j) * wBond[c] + (lmZ ? lmZ[t] : 0.f);
}

// a STREAMED z_init (a card short of room): neither it nor the language model's pair is kept - each loop
// makes its rows a block at a time from the per-token states and adds them in (zInitK's sum, in its order)
struct ZInitStream { const float* rows; const float* cols; const float* s; int P; };
inline ZInitStream ZINIT_STREAM{};
template <class TZ>
__global__ void zInitAddRowsK(TZ* z, const float* rows, const float* cols, RelIdx rel, Bonds bonds, const float* wBond,
                              const float* lm, int T, int C, size_t r0, size_t cnt) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt * C) return;
  int c = (int)(t % C); size_t ij = r0 + t / C; int i = (int)(ij / T), j = (int)(ij % T);
  // (lm null: z_init without the language model's term - the released models' recycle, which injects that pair itself)
  const float add = rows[(size_t)i * C + c] + cols[(size_t)j * C + c] + relPosAt(rel, i, j, c, C) + bondAt(bonds, i, j) * wBond[c] + (lm ? lm[t] : 0.f);
  if constexpr (std::is_same_v<TZ, float>) z[r0 * C + t] += add;
  else z[r0 * C + t] = __float2bfloat16(__bfloat162float(z[r0 * C + t]) + add);
}
// the trunk's pair held in bf16 from the recycle on (a card short of room, where every block takes the fused bf16
// forms): half the bytes of the f32 z the trunk and every reader after it held - 25 GB at 4,940 tokens, where ESMFold2
// ran out in the trunk's triangle. The recycle's arithmetic stays f32 a chunk of rows at a time; set by ef2.cu
inline bool EF2_Z16 = false;
inline void zInitAddStreamed(float* z, int T, int C) {
  const ZInitStream& zs = ZINIT_STREAM;
  int bi = lmPairBlock(T, zs.P);
  float* lm = scratch<float>("zi.lmRows", (size_t)bi * T * zs.P);
  for (int i0 = 0; i0 < T; i0 += bi) {
    int b = std::min(bi, T - i0); size_t cells = (size_t)b * T;
    lmPairRows(zs.s, T, zs.P, i0, b, lm);
    if (EF2_Z16) zInitAddRowsK<<<blocks(cells * C), 256, 0, STREAM>>>(reinterpret_cast<__nv_bfloat16*>(z), zs.rows, zs.cols, relIdx(),
                   BONDS, F("featuriser/tokenBonds"), lm, T, C, (size_t)i0 * T, cells);
    else zInitAddRowsK<<<blocks(cells * C), 256, 0, STREAM>>>(z, zs.rows, zs.cols, relIdx(), BONDS, F("featuriser/tokenBonds"),
                                                              lm, T, C, (size_t)i0 * T, cells);
  }
}
inline void zInit(int T, int C, const float* sInputs, int Si, const float* lmZ, float* z, bool check) {
  size_t P = (size_t)T * T;
  float* rows = scratch<float>("zi.rows", (size_t)T * C); float* cols = scratch<float>("zi.cols", (size_t)T * C);
  gemm(sInputs, F("featuriser/zInit1"), rows, T, Si, C);
  gemm(sInputs, F("featuriser/zInit2"), cols, T, Si, C);
  if (check) {
    checkOracle("z_init_1", rows, (size_t)T * C, "o/z_init_1");
    checkOracle("z_init_2", cols, (size_t)T * C, "o/z_init_2");
    float* rel = scratch<float>("zi.rel", P * C);
    relPosK<<<blocks(P * C), 256, 0, STREAM>>>(relIdx(), rel, T, C);
    checkOracle("rel_pos", rel, P * C, "o/rel_pos");
  }
  zInitK<<<blocks(P * C), 256, 0, STREAM>>>(rows, cols, relIdx(), BONDS, F("featuriser/tokenBonds"), lmZ, z, T, C);
}

// ---------------------------------------------------------------- the trunk, float32
__global__ void triSplitInterleavedK(const float* __restrict__ proj, const float* __restrict__ gate,
                                     const float* __restrict__ mask, float* __restrict__ a, float* __restrict__ b,
                                     size_t pairs, int C) {
  __shared__ float tileA[32][33], tileB[32][33];
  size_t r0 = (size_t)blockIdx.x * 32;
  int c0 = (int)blockIdx.y * 32;
  int tx = threadIdx.x, ty = threadIdx.y;
  int cLoad = c0 + tx;
  #pragma unroll
  for (int ry = ty; ry < 32; ry += 8) {
    size_t r = r0 + ry;
    float va = 0.f, vb = 0.f;
    if (r < pairs && cLoad < C) {
      float m = __ldg(mask + r);
      float2 pr = __ldg(reinterpret_cast<const float2*>(proj + r * 2 * C) + cLoad);
      float2 gt = __ldg(reinterpret_cast<const float2*>(gate + r * 2 * C) + cLoad);
      va = pr.x * m / (1.f + expf(-gt.x));
      vb = pr.y * m / (1.f + expf(-gt.y));
    }
    tileA[ry][tx] = va;
    tileB[ry][tx] = vb;
  }
  __syncthreads();
  size_t rStore = r0 + tx;
  if (rStore < pairs) {
    #pragma unroll
    for (int cy = ty; cy < 32; cy += 8) {
      int c = c0 + cy;
      if (c < C) {
        size_t at = (size_t)c * pairs + rStore;
        a[at] = tileA[tx][cy];
        b[at] = tileB[tx][cy];
      }
    }
  }
}
__global__ void fillK(float* out, float v, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) out[t] = v;
}

inline void triangle(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing) {
  size_t P = (size_t)L * L;
  float* xn = scratch<float>("tri.xn", P * C);
  layerNorm(pair, xn, P, C, F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"));
  float* proj = scratch<float>("tri.proj", P * 2 * C); float* gate = scratch<float>("tri.gate", P * 2 * C);
  gemm(xn, F(Tn + "projection"), proj, P, C, 2 * C);
  gemm(xn, F(Tn + "gate"), gate, P, C, 2 * C);
  float* a = scratch<float>("tri.a", P * C); float* b = scratch<float>("tri.b", P * C);
  triSplitInterleavedK<<<dim3((unsigned)((P + 31) / 32), (unsigned)((C + 31) / 32)), dim3(32, 8), 0, STREAM>>>(
      proj, gate, mask, a, b, P, C);
  float* prod = scratch<float>("tri.prod", P * C);
  const float one = 1.f, zero = 0.f;
  // per channel (row-major [i][k] planes): outgoing out[i,j] = sum_k a[i,k] b[j,k]; incoming sum_k a[k,j] b[k,i]
  if (outgoing)
    CB(cublasSgemmStridedBatched(H, CUBLAS_OP_T, CUBLAS_OP_N, L, L, L, &one, b, L, P, a, L, P, &zero, prod, L, P, C));
  else
    CB(cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_T, L, L, L, &one, a, L, P, b, L, P, &zero, prod, L, P, C));
  float* rowsP = scratch<float>("tri.rows", P * C);
  if ((C == 256 || C == 128) && (size_t)C * 33 * 4 <= 48 * 1024) {
    centerNormHK<float><<<(unsigned)((P + 31) / 32), 256, (size_t)C * 33 * 4, STREAM>>>(
        prod, rowsP, P, C, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), L, L);
  } else {
    channelMajorToRowsTileK<<<dim3((unsigned)((P + 31) / 32), (unsigned)((C + 31) / 32)), dim3(32, 8), 0, STREAM>>>(
        prod, rowsP, P, C);
    layerNorm(rowsP, rowsP, P, C, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"));
  }
  float* out = scratch<float>("tri.out", P * C);
  gemm(rowsP, F(Tn + "outputProjection"), out, P, C, C);
  float* g = scratch<float>("tri.g", P * C);
  gemm(xn, F(Tn + "gatingLinear"), g, P, C, C);
  gateMulAddK<<<blocks((C & 3) == 0 ? P * (size_t)(C >> 2) : P * C), 256, 0, STREAM>>>(pair, out, g, P * C);
}
// the SwiGLU transition over any rows (the MSA encoder's MSA track too), residual added
inline void rowsTransition(float* x, size_t P, int C, const std::string& Tn) {
  if (FAST) { transitionFast(x, P, C, Tn); return; }
  float* pair = x; int I = (int)dimOf("f/" + Tn + "transition2", 0);
  float* xn = scratch<float>("tr.xn", P * C);
  layerNorm(pair, xn, P, C, F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"));
  // a chunk of rows at a time: the widened rows are 2I per pair
  size_t chunk = std::max<size_t>(1, ((size_t)64 << 20) / (2 * (size_t)I));
  float* h = scratch<float>("tr.h", std::min(P, chunk) * 2 * I); float* g = scratch<float>("tr.g", std::min(P, chunk) * I);
  for (size_t r0 = 0; r0 < P; r0 += chunk) {
    size_t r = std::min(chunk, P - r0);
    gemm(xn + r0 * C, F(Tn + "transition1"), h, r, C, 2 * I);
    swigluK<<<blocks((I & 3) == 0 ? r * (size_t)(I >> 2) : r * I), 256, 0, STREAM>>>(h, g, r, I);
    gemm(g, F(Tn + "transition2"), pair + r0 * C, r, I, C, 1.f);
  }
}
inline void pairTransition(float* pair, int L, int C, const std::string& Tn) { rowsTransition(pair, (size_t)L * L, C, Tn); }
// the 256-channel block on the fused kernels (fused256.cuh): triInK -> the f16 contraction -> triangleOutK,
// and transitionUpK -> the second GEMM (cuBLASLt, the residual as beta)
#include "../../af3/src/tricontract.cuh"
#include "fp8tri.cuh"
// a and b in bf16 and the product written bf16 (AF3's triangle: TRI_BF16), half the bytes of the f32 product
// both ways; LOCALFOLD_EF2_TRI_F16=1 keeps f16 operands and the f32 product
inline bool EF2_TRI_BF16 = !getenv("LOCALFOLD_EF2_TRI_F16");
template <class TA, class TP>
inline void triangle256As(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing,
                          cudaDataType ta, cudaDataType tp) {
  int Lp = (L + 7) / 8 * 8; size_t plane = (size_t)Lp * Lp;
  half* t2 = scratch<half>("ftri.t2", plane * C);
  if constexpr (std::is_same_v<TA, __nv_bfloat16> && std::is_same_v<TP, __nv_bfloat16>) {
    // FP8 operands where the card has FP8 tensor instructions (fp8Tensor): both directions in the outgoing layout - the
    // incoming one's input kernel reading the pair transposed (RectMap's T) - through an e4m3 GEMM into the bf16 product.
    // LOCALFOLD_TRI_TN=1 takes the same layouts in bf16 (the check of the transposed form on a card without FP8)
    static const bool tn = getenv("LOCALFOLD_TRI_TN") && atoi(getenv("LOCALFOLD_TRI_TN"));
    if (fp8Tensor() || tn) {
      const bool f8 = fp8Tensor();
      // (an FP8 GEMM's leading dimensions are whole multiples of 16 elements: the padded plane to 16, not 8)
      Lp = (L + 15) / 16 * 16; plane = (size_t)Lp * Lp;
      t2 = scratch<half>("ftri.t2", plane * C);
      void* a = f8 ? (void*)scratch<__nv_fp8_e4m3>("ftri.a8", plane * C) : (void*)scratch<TA>("ftri.a", plane * C);
      void* b = f8 ? (void*)scratch<__nv_fp8_e4m3>("ftri.b8", plane * C) : (void*)scratch<TA>("ftri.b", plane * C);
      RectMap rm; rm.T = !outgoing;
      // ...and on the FP8 form the output gate t2 e4m3 as well (an approximation: the sigmoid's argument to 3 mantissa bits;
      // half the bytes of the [rows, C] gate the input kernel writes and the output kernel reads). LOCALFOLD_EF2_T2_FP8=0: f16
      static const bool t28 = !getenv("LOCALFOLD_EF2_T2_FP8") || atoi(getenv("LOCALFOLD_EF2_T2_FP8")) != 0;
      __nv_fp8_e4m3* t2q = f8 && t28 ? scratch<__nv_fp8_e4m3>("ftri.t28", plane * C) : nullptr;
      // ...and the input kernel itself on e4m3 MMAs where the card has them (fp8tri.cuh: triIn256K's form, half its
      // fragments and stage bytes), the f16-MMA kernel where that form does not apply
      if (f8 && f8t::triIn(Tn, pair, mask, F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"), (__nv_fp8_e4m3*)a, (__nv_fp8_e4m3*)b,
                           t2q ? (void*)t2q : (void*)t2, t2q != nullptr, L, Lp, plane, rm, C)) {}
      else if (f8 && t2q) triIn256<__nv_fp8_e4m3, __nv_fp8_e4m3>(pair, mask, Tn, (__nv_fp8_e4m3*)a, (__nv_fp8_e4m3*)b, t2q, L, Lp, plane, rm);
      else if (f8) triIn256<__nv_fp8_e4m3>(pair, mask, Tn, (__nv_fp8_e4m3*)a, (__nv_fp8_e4m3*)b, t2, L, Lp, plane, rm);
      else triIn256<TA>(pair, mask, Tn, (TA*)a, (TA*)b, t2, L, Lp, plane, rm);
      TP* prod = scratch<TP>("ftri.prod", plane * C);
      // (incoming P[i][j] = sum_k a[k][j] b[k][i]: with a', b' the transposed operands, sum_k b'[i][k] a'[j][k])
      if (outgoing) triContractTN(Lp, plane, C, 1.f, a, b, prod, f8);
      else triContractTN(Lp, plane, C, 1.f, b, a, prod, f8);
      // (the output kernel's weight stages 32 columns wide on sm_12x - half the stage barriers for twice the stage bytes,
      // two 44 KB blocks an SM where the 16-column form's 37 KB fit two as well: on a Colab RTX PRO 6000 the kernel 159 ->
      // 152 ms of a 783-token fold, the fold 684 -> 674; 8-warp blocks lost, 167. ef2/README.md)
      if (t2q && ccMajor() == 12) triangleOut<4, TP, __nv_fp8_e4m3, 32>(prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), (const __nv_fp8_e4m3*)t2q, pair, L, Lp);
      else if (t2q) triangleOut<4, TP, __nv_fp8_e4m3>(prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), (const __nv_fp8_e4m3*)t2q, pair, L, Lp);
      else triangleOut<4>(prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2, pair, L, Lp);
      return;
    }
  }
  TA* a = scratch<TA>("ftri.a", plane * C); TA* b = scratch<TA>("ftri.b", plane * C);
  triIn256<TA>(pair, mask, Tn, a, b, t2, L, Lp, plane);
  TP* prod = scratch<TP>("ftri.prod", plane * C);
  if constexpr (std::is_same_v<TA, __nv_bfloat16>) {   // af3's contraction, a cached plan at every size
    triContractBf16(outgoing, Lp, plane, C, 1.f, a, b, prod, true);
  } else {
  const float one = 1.f, zero = 0.f;
  if (outgoing)
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, Lp, Lp, Lp, &one, b, ta, Lp, plane, a, ta, Lp,
                                  plane, &zero, prod, tp, Lp, plane, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  else
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_T, Lp, Lp, Lp, &one, a, ta, Lp, plane, b, ta, Lp,
                                  plane, &zero, prod, tp, Lp, plane, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
  triangleOut<4>(prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2, pair, L, Lp);
}
inline bool bf16Mma() {          // bf16 MMA: Ampere on (a T4's contraction stays f16 into f32)
  static int major = ccMajor();
  return major >= 8;
}
inline void triangle256(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing) {
  if (EF2_TRI_BF16 && bf16Mma()) triangle256As<__nv_bfloat16, __nv_bfloat16>(pair, mask, L, C, Tn, outgoing, CUDA_R_16BF, CUDA_R_16BF);
  else triangle256As<half, float>(pair, mask, L, C, Tn, outgoing, CUDA_R_16F, CUDA_R_32F);
}
#include "transf8.cuh"
// pair (bf16) += x (f32), four elements a thread: a T4's down projection, f32 a chunk of rows, into its 16-bit pair
__global__ void addIntoBf16K(const float4* __restrict__ x, uint2* __restrict__ pair, size_t n4) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const float4 v = x[i];
  uint2 u = pair[i];
  __nv_bfloat162* h0 = reinterpret_cast<__nv_bfloat162*>(&u.x); __nv_bfloat162* h1 = reinterpret_cast<__nv_bfloat162*>(&u.y);
  const float2 a = __bfloat1622float2(*h0), b = __bfloat1622float2(*h1);
  *h0 = __floats2bfloat162_rn(a.x + v.x, a.y + v.y);
  *h1 = __floats2bfloat162_rn(b.x + v.z, b.y + v.w);
  pair[i] = u;
}
inline void transition256(float* pair, size_t P, int C, const std::string& Tn) {
  int I = (int)dimOf("f/" + Tn + "transition2", 0);
  // whole waves of transitionUpK within ~64 MB of widened rows (see transitionUpWaveRows) - or 1 GB where the card
  // has the room: fewer, larger down-projection GEMMs, which cuBLAS runs on a faster kernel past ~100k rows. The
  // trunk at 988 tokens 2556 -> 2485 ms (-2.8%), at 494 601 -> 598, at 261 194 -> 193, byte-identical on all three
  const size_t budget = roomFor((size_t)1 << 30, {"ftr.g", "ftr.gbf"}) ? (size_t)1 << 30 : (size_t)64 << 20;
  static std::map<std::string, half*> w1tCache;
  static const bool w1tHook = (FORGET_HOOKS.push_back([] { w1tCache.clear(); }), true);
  (void)w1tHook;
  half* w1t = nullptr;
  auto it = w1tCache.find(Tn);
  if (it != w1tCache.end()) {
    w1t = it->second;
  } else if (roomFor((size_t)512 << 20)) {
    w1t = wpool<half>((size_t)2 * C * I);
    tileTransitionUp(Fh(Tn + "transition1"), C, I, w1t);
    w1tCache[Tn] = w1t;
  } else {
    w1t = scratch<half>("ftr.w1t", (size_t)2 * C * I);
    tileTransitionUp(Fh(Tn + "transition1"), C, I, w1t);
  }
  if (!fused256Big()) {            // a T4: the 16-warp form, its rows normed in rounds (byte-identical)
    constexpr int WU = 16, R = 16 * WU;
    constexpr size_t smem = transitionUpSmem<256, WU, 16, 8>();
    size_t chunk = transitionUpChunkRows<256, WU, 16, 8>(smem, budget / (2 * (size_t)I));
    half* g = scratch<half>("ftr.g", std::min(P, chunk) * I);
    if (PAIR16) {
      // (the pair bf16 on a card with no bf16 tensor instructions: the up kernel reads it as such, the down
      //  projection is f16 into an f32 chunk of rows, added into the pair - one rounding to bf16, as the bf16 GEMM's)
      using B16 = __nv_bfloat16;
      float* o = scratch<float>("ftr.o32", std::min(P, chunk) * C);
      static bool attr16 = false;
      if (!attr16) { smemAttr((transitionUpK<256, WU, 16, 8, B16>), (int)smem); attr16 = true; }
      for (size_t r0 = 0; r0 < P; r0 += chunk) {
        size_t r = std::min(chunk, P - r0);
        B16* rows = reinterpret_cast<B16*>(pair) + r0 * C;
        transitionUpK<256, WU, 16, 8, B16><<<(unsigned)((r + R - 1) / R), 32 * WU, smem, STREAM>>>(
          reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, g, r, I);
        ltGemm(g, Fh(Tn + "transition2"), o, false, r, I, C, nullptr, false, 0.f);
        addIntoBf16K<<<blocks(r * C / 4), 256, 0, STREAM>>>(reinterpret_cast<const float4*>(o), reinterpret_cast<uint2*>(rows), r * C / 4);
      }
      return;
    }
    static bool attr = false;
    if (!attr) { smemAttr((transitionUpK<256, WU, 16, 8>), (int)smem); attr = true; }
    for (size_t r0 = 0; r0 < P; r0 += chunk) {
      size_t r = std::min(chunk, P - r0);
      transitionUpK<256, WU, 16, 8><<<(unsigned)((r + R - 1) / R), 32 * WU, smem, STREAM>>>(
        pair + r0 * C, F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, g, r, I);
      ltGemm(g, Fh(Tn + "transition2"), pair + r0 * C, false, r, I, C, nullptr, false, 1.f);
    }
    return;
  }
  size_t chunk = transitionUpChunkRows<256, 8>(transitionUpSmem<256, 8>(), budget / (2 * (size_t)I));
  if (PAIR16) {
    // a bf16 pair: the gated rows in bf16 and the second GEMM bf16 throughout, accumulating straight into the pair
    using B16 = __nv_bfloat16;
    constexpr int WU = 8, R = 16 * WU;
    constexpr size_t smem = transitionUpSmem<256, WU>();
    // A card whose multiprocessor holds ONE block of the 8-warp form (67.6 KB: a GB10's ~99 KB an SM, where an A100's
    // 164 KB holds two) takes the mid form - the same 8 warps with 16-column stages and the rows normed in four
    // rounds, 33 KB held to 128 registers so two blocks an SM run. Every form sums in the same order (byte-identical).
    // LOCALFOLD_EF2_TRANS_FORM=big|mid forces one.
    static const bool mid = [] {
      const char* e = getenv("LOCALFOLD_EF2_TRANS_FORM");
      if (e) return std::string(e) == "mid";
      int dev = 0, perSm = 0; CK(cudaGetDevice(&dev));
      CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
      return (size_t)perSm < 2 * (transitionUpSmem<256, 8>() + 1024);
    }();
    // ...and on a card with FP8 tensor instructions (fp8Tensor: a GB10) the gated rows written e4m3 and the second GEMM in
    // FP8 (fp8GemmTN, accumulating into the bf16 pair): half the bytes of the [rows, I] rows both ways - the GEMM and the
    // widening are memory-bound there. W2 is held e4m3 transposed (the TN layout an FP8 GEMM takes) at a per-tensor scale
    // (448 / max|W2|: its ~0.04 weights would otherwise sit in e4m3's subnormals), undone by alpha; the gated rows unscaled,
    // as the triangle's FP8 operands are. LOCALFOLD_EF2_TRANS_FP8=0 keeps bf16.
    static const bool f8 = fp8Tensor() && (!getenv("LOCALFOLD_EF2_TRANS_FP8") || atoi(getenv("LOCALFOLD_EF2_TRANS_FP8")) != 0);
    if (mid && f8) {
      using F8 = __nv_fp8_e4m3;
      struct W8 { const F8* w; float alpha; };
      static std::map<std::string, W8> w8Cache;
      static const bool w8Hook = (FORGET_HOOKS.push_back([] { w8Cache.clear(); }), true);
      (void)w8Hook;
      auto wit = w8Cache.find(Tn);
      if (wit == w8Cache.end()) {
        std::vector<float> w2((size_t)I * C);
        CK(cudaMemcpy(w2.data(), F(Tn + "transition2"), w2.size() * 4, cudaMemcpyDeviceToHost));   // [I][C]
        float amax = 0.f; for (float v : w2) amax = std::max(amax, std::fabs(v));
        const float sc = amax > 0.f ? 448.f / amax : 1.f;
        std::vector<F8> t((size_t)C * I);
        for (int i = 0; i < I; ++i) for (int c = 0; c < C; ++c) t[(size_t)c * I + i] = F8(w2[(size_t)i * C + c] * sc);
        F8* d = wpool<F8>(t.size());
        CK(cudaMemcpy(d, t.data(), t.size(), cudaMemcpyHostToDevice));
        wit = w8Cache.emplace(Tn, W8{d, 1.f / sc}).first;
      }
      constexpr size_t smemM = transitionUpSmem<256, WU, 16, 4>();
      size_t chunkM = transitionUpChunkRows<256, WU, 16, 4>(smemM, budget / (2 * (size_t)I));
      F8* gm = scratch<F8>("ftr.g8", std::min(P, chunkM) * I);
      static bool attrF = false;
      if (!attrF) { smemAttr((transitionUpK<256, WU, 16, 4, B16, F8, 2>), (int)smemM); attrF = true; }
      // ...and the widening itself on the FP8 tensor cores (transf8.cuh: e4m3 LN'd rows and W1, m16n8k32), W1 held e4m3 at a
      // per-tensor scale in the kernel's chunk layout. LOCALFOLD_EF2_TRANSUP_FP8=0 keeps transitionUpK's f16 widening
      static const bool up8 = !getenv("LOCALFOLD_EF2_TRANSUP_FP8") || atoi(getenv("LOCALFOLD_EF2_TRANSUP_FP8")) != 0;
      struct W1q { const F8* w; float invS; };
      static std::map<std::string, W1q> w1qCache;
      static const bool w1qHook = (FORGET_HOOKS.push_back([] { w1qCache.clear(); }), true);
      (void)w1qHook;
      W1q w1q{nullptr, 1.f};
      if (up8 && tf8::BUILT && C == tf8::C && I % tf8::NC == 0) {
        auto qit = w1qCache.find(Tn);
        if (qit == w1qCache.end()) {
          std::vector<half> w1h((size_t)C * 2 * I);                                  // [C][2I]: the a (gate) half, then b
          CK(cudaMemcpy(w1h.data(), Fh(Tn + "transition1"), w1h.size() * 2, cudaMemcpyDeviceToHost));
          float amax = 0.f; for (half v : w1h) amax = std::max(amax, std::fabs(__half2float(v)));
          const float sc = amax > 0.f ? 448.f / amax : 1.f;
          std::vector<F8> q((size_t)C * 2 * I);
          for (int j = 0; j < I / tf8::NC; ++j)
            for (int h = 0; h < 2; ++h)
              for (int n = 0; n < tf8::NC; ++n)
                for (int k = 0; k < C; ++k)
                  q[(((size_t)j * 2 + h) * tf8::NC + n) * C + k] = F8(__half2float(w1h[(size_t)k * 2 * I + h * I + j * tf8::NC + n]) * sc);
          F8* d = wpool<F8>(q.size());
          CK(cudaMemcpy(d, q.data(), q.size(), cudaMemcpyHostToDevice));
          qit = w1qCache.emplace(Tn, W1q{d, 1.f / sc}).first;
        }
        w1q = qit->second;
      }
      for (size_t r0 = 0; r0 < P; r0 += chunkM) {
        size_t r = std::min(chunkM, P - r0);
        B16* rows = reinterpret_cast<B16*>(pair) + r0 * C;
        if (w1q.w)
          tf8::transitionUpF8K<B16><<<(unsigned)((r + tf8::R - 1) / tf8::R), 32 * tf8::WARPS, tf8::smem(), STREAM>>>(
            reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1q.w, w1q.invS, gm, r, I);
        else
        transitionUpK<256, WU, 16, 4, B16, F8, 2><<<(unsigned)((r + R - 1) / R), 32 * WU, smemM, STREAM>>>(
          reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, gm, r, I);
        fp8GemmTN(C, (int)r, I, wit->second.alpha, wit->second.w, I, 0, gm, I, 0, rows, C, 0, 1, CUDA_R_16BF, 1.f);
      }
      return;
    }
    if (mid) {
      constexpr size_t smemM = transitionUpSmem<256, WU, 16, 4>();
      size_t chunkM = transitionUpChunkRows<256, WU, 16, 4>(smemM, budget / (2 * (size_t)I));
      B16* gm = scratch<B16>("ftr.gbf", std::min(P, chunkM) * I);
      static bool attrM = false;
      if (!attrM) { smemAttr((transitionUpK<256, WU, 16, 4, B16, B16, 2>), (int)smemM); attrM = true; }
      const float oneM = 1.f;
      for (size_t r0 = 0; r0 < P; r0 += chunkM) {
        size_t r = std::min(chunkM, P - r0);
        B16* rows = reinterpret_cast<B16*>(pair) + r0 * C;
        transitionUpK<256, WU, 16, 4, B16, B16, 2><<<(unsigned)((r + R - 1) / R), 32 * WU, smemM, STREAM>>>(
          reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, gm, r, I);
        const __nv_bfloat16* w2 = Wbf("f/" + Tn + "transition2");
        CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, (int)r, I, &oneM, w2, CUDA_R_16BF, C, gm,
                        CUDA_R_16BF, I, &oneM, rows, CUDA_R_16BF, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      }
      return;
    }
    B16* g = scratch<B16>("ftr.gbf", std::min(P, chunk) * I);
    static bool attr = false;
    if (!attr) { smemAttr((transitionUpK<256, WU, 32, 1, B16, B16>), (int)smem); attr = true; }
    const float one = 1.f;
    for (size_t r0 = 0; r0 < P; r0 += chunk) {
      size_t r = std::min(chunk, P - r0);
      B16* rows = reinterpret_cast<B16*>(pair) + r0 * C;
      transitionUpK<256, WU, 32, 1, B16, B16><<<(unsigned)((r + R - 1) / R), 32 * WU, smem, STREAM>>>(
        reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, g, r, I);
      const __nv_bfloat16* w2 = Wbf("f/" + Tn + "transition2");
      CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, (int)r, I, &one, w2, CUDA_R_16BF, C, g,
                      CUDA_R_16BF, I, &one, rows, CUDA_R_16BF, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    return;
  }
  half* g = scratch<half>("ftr.g", std::min(P, chunk) * I);
  for (size_t r0 = 0; r0 < P; r0 += chunk) {
    size_t r = std::min(chunk, P - r0);
    transitionUp<8>(pair + r0 * C, F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, g, r, I);
    ltGemm(g, Fh(Tn + "transition2"), pair + r0 * C, false, r, I, C, nullptr, false, 1.f);
  }
}
#include "../../af3/src/triblocked.cuh"
// one operand's [projection | gate] (C, 2C) f16 from the interleaved projection and gate (column 2ch is a's
// channel ch, 2ch + 1 b's), side 0 = a
__global__ void operandInterleavedK(const float* proj, const float* gate, half* w, int C, int side) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * 2 * C) return;
  int k = (int)(t / (2 * C)), o = (int)(t % (2 * C));
  w[t] = __float2half(o < C ? proj[(size_t)k * 2 * C + 2 * o + side] : gate[(size_t)k * 2 * C + 2 * (o - C) + side]);
}
// the triangle multiplication in output blocks (af3/src/triblocked.cuh), for a card short of room
inline void triangleBlockedEf2(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing) {
  static std::map<std::pair<std::string, int>, half*> ops;     // (a derived weight: forgotten with the others)
  static bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, p] : ops) CK(cudaFree(p)); ops.clear(); }); hooked = true; }
  auto opOf = [&](int side) {
    auto key = std::make_pair(Tn, side);
    auto it = ops.find(key);
    if (it != ops.end()) return it->second;
    half* w = dallocT<half>((size_t)C * 2 * C);
    operandInterleavedK<<<blocks((size_t)C * 2 * C), 256, 0, STREAM>>>(F(Tn + "projection"), F(Tn + "gate"), w, C, side);
    return ops[key] = w;
  };
  TriBlockedW w{ F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"), opOf(0), opOf(1), nullptr, nullptr,
                 F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), nullptr,
                 Fh(Tn + "gatingLinear"), nullptr };
  triangleBlockedHalf(pair, mask, L, C, w, outgoing, (size_t)64 << 20);
}
// the blocks on the whole form's streaming kernels (af3's triangleBlockedFused): the input kernel over the whole
// plane for b alone, then over each block's rectangle for a and its gating rows, a bf16 contraction, and the output
// kernel over the rectangle - where triangleBlockedHalf ran an LN, a GEMM and a transposing gate a chunk and five passes
// on the way out. 2,470 tokens forced big: the fold's GPU time 43.3 -> 24.3 s (the whole form 20.3); 5CAJ forced big
// 0.023 A from the whole form (the old blocks 0.025)
// ...in FP8 where the card has FP8 tensor instructions, both directions in the outgoing GEMM's layout (as af3's
// triangleBlockedTN: the incoming operands read transposed, the plane and blocks padded to 16); LOCALFOLD_TRI_TN=1 the
// same layouts in bf16
template <class TQ>
inline void triangleBlockedTNEf2(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing) {
  using B16 = __nv_bfloat16;
  constexpr bool F8 = sizeof(TQ) == 1;
  const int Lp = (L + 15) / 16 * 16; const size_t plane = (size_t)Lp * Lp;
  TQ* b = scratch<TQ>("trib.bq", plane * C);
  int width = (int)std::max<size_t>(16, std::min<size_t>(Lp, ((size_t)64 << 20) / C / Lp / 16 * 16));
  {
    size_t f, t; deviceMemInfo(&f, &t);
    size_t perRow = (size_t)Lp * C * (sizeof(TQ) + 4), spare = f > t / 16 ? f - t / 16 : 0;
    width = (int)std::max<size_t>(width, std::min<size_t>(Lp, std::min<size_t>(spare / perRow, 1024) / 16 * 16));
  }
  TQ* a = scratch<TQ>("trib.aq", (size_t)width * Lp * C);
  B16* prod = scratch<B16>("trib.pbf", (size_t)width * Lp * C);
  half* t2 = scratch<half>("trib.t2", (size_t)width * Lp * C);
  auto gemm = [&](int m, int nn, const TQ* A, int lda, long long sA, const TQ* B, long long sB, int ldc, long long sC) {
    if constexpr (F8) fp8GemmTN(m, nn, Lp, 1.f, A, lda, sA, B, Lp, sB, prod, ldc, sC, C);
    else bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, m, nn, Lp, 1.f, A, lda, sA, B, Lp, sB, prod, ldc, sC, C);
  };
  RectMap whole; whole.T = !outgoing;
  triIn256<TQ>(pair, mask, Tn, nullptr, b, nullptr, L, Lp, plane, whole);
  for (int k0 = 0; k0 < L; k0 += width) {
    int w = std::min(width, Lp - k0);
    const size_t rs = (size_t)w * Lp;
    RectMap rin{k0, Lp, 0, rs}; rin.T = !outgoing;
    triIn256<TQ>(pair, mask, Tn, a, nullptr, t2, L, Lp, plane, rin);
    if (outgoing) gemm(Lp, w, b, Lp, (long long)plane, a, (long long)rs, Lp, (long long)rs);
    else gemm(w, Lp, a, Lp, (long long)rs, b, (long long)plane, w, (long long)rs);
    triangleOut<4>(prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2, pair, L, Lp,
                   outgoing ? rin : RectMap{0, w, k0, rs});
  }
  releaseScratch({ "trib." });
}
__global__ void ef2ToBf16K(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n);     // (below)
// TA, TP: the operands' and the product's types - bf16 into bf16 where the card has bf16 tensor instructions, and on
// one that has not (a T4, sm_75) f16 operands into an f32 product a block at a time. The PAIR's type is neither: the
// input and output kernels read and write it bf16 under PAIR16 whatever they are handed as operands, which is what
// lets a T4 hold its pair in 16 bits (ef2.cu's EF2_Z16).
template <class TA, class TP>
inline void triangleBlockedFusedAs(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing) {
  constexpr bool BF = std::is_same_v<TA, __nv_bfloat16>;
  const int Lp = (L + 7) / 8 * 8; const size_t plane = (size_t)Lp * Lp;
  TA* b = scratch<TA>("trib.bbf", plane * C);
  int width = (int)std::max<size_t>(8, std::min<size_t>(Lp, ((size_t)64 << 20) / C / Lp / 8 * 8));
  {
    size_t f, t; deviceMemInfo(&f, &t);
    // a, its gating rows, the product (bf16: 6 bytes a channel; an f32 product and its bf16 copy: 10)
    size_t perRow = (size_t)Lp * C * (BF ? 6 : 10), spare = f > t / 16 ? f - t / 16 : 0;
    width = (int)std::max<size_t>(width, std::min<size_t>(Lp, std::min<size_t>(spare / perRow, 1024) / 8 * 8));
  }
  TA* a = scratch<TA>("trib.abf", (size_t)width * Lp * C);
  TP* prod = scratch<TP>(BF ? "trib.pbf" : "trib.p32", (size_t)width * Lp * C);
  half* t2 = scratch<half>("trib.t2", (size_t)width * Lp * C);
  auto gemms = [&](cublasOperation_t oa, cublasOperation_t ob, int m, int nn, const TA* A, int lda, long long sA, const TA* B,
                   int ldb, long long sB, int ldc, long long sC) {
    if constexpr (BF) bf16Gemms(oa, ob, m, nn, Lp, 1.f, A, lda, sA, B, ldb, sB, prod, ldc, sC, C);
    else {
      const float one = 1.f, zero = 0.f;
      CB(cublasGemmStridedBatchedEx(H, oa, ob, m, nn, Lp, &one, A, CUDA_R_16F, lda, sA, B, CUDA_R_16F, ldb, sB, &zero, prod,
                                    CUDA_R_32F, ldc, sC, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
  };
  triIn256<TA>(pair, mask, Tn, nullptr, b, nullptr, L, Lp, plane);
  for (int k0 = 0; k0 < L; k0 += width) {
    int w = std::min(width, Lp - k0);
    RectMap rm = outgoing ? RectMap{k0, Lp, 0, (size_t)w * Lp} : RectMap{0, w, k0, (size_t)Lp * w};
    triIn256<TA>(pair, mask, Tn, a, nullptr, t2, L, Lp, plane, rm);
    if (outgoing) gemms(CUBLAS_OP_T, CUBLAS_OP_N, Lp, w, b, Lp, (long long)plane, a, Lp, (long long)rm.size, Lp, (long long)rm.size);
    else gemms(CUBLAS_OP_N, CUBLAS_OP_T, w, Lp, a, w, (long long)rm.size, b, Lp, (long long)plane, w, (long long)rm.size);
    if constexpr (BF) {
      triangleOut<4>(prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2, pair, L, Lp, rm);
    } else {
      // (the output kernel's rectangle form reads a 16-bit product: the block's f32 one narrowed to bf16 first - the
      //  same rounding the bf16 contraction makes where the card has one)
      const size_t ne = rm.size * (size_t)C;
      __nv_bfloat16* p16 = scratch<__nv_bfloat16>("trib.pbf", (size_t)width * Lp * C);
      ef2ToBf16K<<<blocks((ne & 3) == 0 ? (ne >> 2) : ne), 256, 0, STREAM>>>(reinterpret_cast<const float*>(prod), p16, ne);
      triangleOut<4>(p16, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2, pair, L, Lp, rm);
    }
  }
  releaseScratch({ "trib." });
}
inline void triangleBlockedFusedEf2(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing) {
  static const bool tnBf16 = getenv("LOCALFOLD_TRI_TN") && atoi(getenv("LOCALFOLD_TRI_TN"));
  if (fp8Tensor()) { triangleBlockedTNEf2<__nv_fp8_e4m3>(pair, mask, L, C, Tn, outgoing); return; }
  if (tnBf16) { triangleBlockedTNEf2<__nv_bfloat16>(pair, mask, L, C, Tn, outgoing); return; }
  if (bf16Mma()) triangleBlockedFusedAs<__nv_bfloat16, __nv_bfloat16>(pair, mask, L, C, Tn, outgoing);
  else triangleBlockedFusedAs<half, float>(pair, mask, L, C, Tn, outgoing);
}
inline void trunkBlock(float* pair, const float* mask, int L, int C, const std::string& prefix, int b) {
  std::string B = prefix + "/" + std::to_string(b) + "/";
  // on a card short of room, the triangles in output blocks where the whole forms would not fit with room
  // to spare (the transitions already go a chunk of rows at a time)
  if (FAST && shortPair((size_t)L * L, C)) {
    int Lp = (L + 7) / 8 * 8; size_t plane = (size_t)Lp * Lp;
    if (!roomFor(5 * plane * C * 2, { "ftri.a", "ftri.b", "ftri.t2", "ftri.prod", "ftri.xn", "ftri.pg", "ftri.cn", "ftri.out" })) {
      releaseScratch({ "ftri." });
      static const bool fusedBlocks = !getenv("LOCALFOLD_TRIB_FUSED") || atoi(getenv("LOCALFOLD_TRIB_FUSED"));
      if (fusedBlocks && FUSED256 && C == 256 && L >= FUSED256_MIN_TOKENS && fused256Fits() && (EF2_TRI_BF16 || !bf16Mma()) &&
          (bf16Mma() || PAIR16)) {      // (a T4: the fused blocks where its pair is 16-bit - ef2.cu, EF2_Z16)
        triangleBlockedFusedEf2(pair, mask, L, C, B + "triangleMultiplicationOutgoing/", true);
        triangleBlockedFusedEf2(pair, mask, L, C, B + "triangleMultiplicationIncoming/", false);
      } else {
        triangleBlockedEf2(pair, mask, L, C, B + "triangleMultiplicationOutgoing/", true);
        triangleBlockedEf2(pair, mask, L, C, B + "triangleMultiplicationIncoming/", false);
      }
      if (FUSED256 && C == 256 && L >= FUSED256_MIN_TOKENS && fused256Fits()) transition256(pair, (size_t)L * L, C, B + "pairTransition/");
      else transitionFast(pair, (size_t)L * L, C, B + "pairTransition/");
      return;
    }
  }
  // the fused kernels' 64-128-pair tiles leave a small pair track's device idle: measured, warm, trunk of
  // 4 passes - 68 tokens 43.2 ms unfused against 52.7 fused; 92: 71.5 / 58.3; 195: 201 / 190;
  // 261: 368 / 320; 476: 1131 / 953
  if (FAST && FUSED256 && C == 256 && L >= FUSED256_MIN_TOKENS && fused256Fits()) {
    triangle256(pair, mask, L, C, B + "triangleMultiplicationOutgoing/", true);
    triangle256(pair, mask, L, C, B + "triangleMultiplicationIncoming/", false);
    transition256(pair, (size_t)L * L, C, B + "pairTransition/");
    return;
  }
  if (FAST) {
    triangleFast(pair, mask, L, C, B + "triangleMultiplicationOutgoing/", true);
    triangleFast(pair, mask, L, C, B + "triangleMultiplicationIncoming/", false);
    transitionFast(pair, (size_t)L * L, C, B + "pairTransition/");
    return;
  }
  triangle(pair, mask, L, C, B + "triangleMultiplicationOutgoing/", true);
  triangle(pair, mask, L, C, B + "triangleMultiplicationIncoming/", false);
  pairTransition(pair, L, C, B + "pairTransition/");
}

// the recycle loop: z (out) = the trunk's last pass
// ---------------------------------------------------------------- the released models' recycle (parcae)
// counter-based randoms: a uniform in [0, 1) from (seed, stream, index), splitmix64 twice - so a fold is the
// same fold for the same seed, whatever the launch shape
__device__ __forceinline__ uint64_t mix64(uint64_t z) {
  z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
__device__ __forceinline__ float uniform01(uint64_t seed, uint64_t stream, uint64_t i) {
  return (float)(mix64(seed ^ mix64(stream * 0x100000001B3ull + i)) >> 40) * (1.f / 16777216.f);
}
// the initial pair state: a normal of std sqrt(2 / (5 C)) truncated at 3 std (biohub's _init_pair_state -
// trunc_normal_, which redraws past the bounds; here a Box-Muller draw redrawn the same way)
// (off: the element's place in the whole pair - a sharded rank's rows draw what one GPU's draw there; TZ bf16 for its share)
template <class TZ = float>
__global__ void truncNormalK(TZ* z, size_t n, float std, uint64_t seed, size_t off = 0) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const size_t g = off + t;
  float v = 0.f;
  for (int k = 0; k < 64; ++k) {
    float u1 = fmaxf(uniform01(seed, 2 * k, g), 1e-7f), u2 = uniform01(seed, 2 * k + 1, g);
    v = sqrtf(-2.f * logf(u1)) * cospif(2.f * u2);
    if (fabsf(v) <= 3.f) break;
  }
  z[t] = (TZ)(fminf(fmaxf(v, -3.f), 3.f) * std);
}
// out = dropout(in, p): zeroed with probability p, else scaled by 1 / (1 - p) (F.dropout, training=True)
template <class TO = float>
__global__ void dropoutK(const float* in, TO* out, size_t n, float p, uint64_t seed, uint64_t stream, size_t off = 0) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  out[t] = (TO)(uniform01(seed, stream, off + t) < p ? 0.f : in[t] / (1.f - p));
}
// z = a * z + y, a per channel, z bf16 (a sharded rank's share)
__global__ void decayUpdate16K(__nv_bfloat16* z, const float* y, const float* a, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  z[t] = __float2bfloat16(a[t % C] * __bfloat162float(z[t]) + y[t]);
}
// z = a * z + y, a per channel (optionally writing a bf16 copy z16Out for the following trunkBlocks)
__global__ void decayUpdateK(float* __restrict__ z, const float* __restrict__ y, const float* __restrict__ a,
                             size_t rows, int C, __nv_bfloat16* __restrict__ z16Out = nullptr) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (((uintptr_t)z | (uintptr_t)y | (uintptr_t)a) & 15) == 0 && ((uintptr_t)z16Out & 7) == 0) {
    int c4 = C >> 2;
    size_t n4 = rows * (size_t)c4;
    if (t >= n4) return;
    int c = ((c4 & (c4 - 1)) == 0) ? (int)(t & (size_t)(c4 - 1)) : (int)(t % c4);
    float4 zv = reinterpret_cast<const float4*>(z)[t];
    float4 yv = __ldg(reinterpret_cast<const float4*>(y) + t);
    float4 av = __ldg(reinterpret_cast<const float4*>(a) + c);
    float4 out = make_float4(av.x * zv.x + yv.x, av.y * zv.y + yv.y, av.z * zv.z + yv.z, av.w * zv.w + yv.w);
    reinterpret_cast<float4*>(z)[t] = out;
    if (z16Out) {
      __nv_bfloat162 b0 = __floats2bfloat162_rn(out.x, out.y);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(out.z, out.w);
      reinterpret_cast<uint2*>(z16Out)[t] = make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
    }
    return;
  }
  if (t >= rows * C) return;
  float v = a[t % C] * z[t] + y[t];
  z[t] = v;
  if (z16Out) z16Out[t] = __float2bfloat16(v);
}
// Fused bf16->f32 + add(zInit) + LayerNorm(recycle/norm) for C == 256, a warp per row
template <class TO = float>
__global__ void __launch_bounds__(256, 4)
recycleNormBf16K(const __nv_bfloat16* __restrict__ p16, const float* __restrict__ zInit,
                 TO* __restrict__ out, size_t rows,
                 const float* __restrict__ scale, const float* __restrict__ offset) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
  if (row >= rows) return;
  int lane = threadIdx.x & 31;
  const __nv_bfloat16* pr = p16 + row * 256;
  const float* zr = zInit + row * 256;
  float xv[8];
  float s = 0.f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int c = k * 32 + lane;
    float v = __bfloat162float(__ldg(pr + c)) + __ldg(zr + c);
    xv[k] = v;
    s += v;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / 256.f, v = 0.f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    float d = xv[k] - mean;
    v += d * d;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / 256.f + 1e-5f);
  TO* yr = out + row * 256;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int c = k * 32 + lane;
    yr[c] = (TO)((xv[k] - mean) * inv * __ldg(scale + c) + __ldg(offset + c));
  }
}
inline bool parcaeRecycle() { return M.has("f/recycle/decay"); }
// ---------------------------------------------------------------- the pair in bf16 through the blocks (EF2_P16)
// Where every block takes the fused 256-channel path on Ampere or later (and the card has room), a run of blocks
// works on a bf16 copy of the pair - the triangle's input and output kernels and the transition read and write
// half the bytes, the transition's second GEMM accumulating into it in bf16 - converted in before the run and out
// after it (the recycle's own arithmetic on z stays f32). LOCALFOLD_PAIR_F32=1 keeps the f32 pair.
__global__ void ef2ToBf16K(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && ((uintptr_t)in & 15) == 0 && ((uintptr_t)out & 7) == 0) {
    size_t n4 = n >> 2;
    if (i < n4) {
      float4 v = __ldg(reinterpret_cast<const float4*>(in) + i);
      __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
      reinterpret_cast<uint2*>(out)[i] = make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
    }
    return;
  }
  if (i < n) out[i] = __float2bfloat16(in[i]);
}
__global__ void ef2FromBf16K(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && ((uintptr_t)in & 7) == 0 && ((uintptr_t)out & 15) == 0) {
    size_t n4 = n >> 2;
    if (i < n4) {
      uint2 u = __ldg(reinterpret_cast<const uint2*>(in) + i);
      float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      reinterpret_cast<float4*>(out)[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    return;
  }
  if (i < n) out[i] = __bfloat162float(in[i]);
}
__global__ void ef2AddBf16K(float* __restrict__ y, const __nv_bfloat16* __restrict__ x, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && ((uintptr_t)y & 15) == 0 && ((uintptr_t)x & 7) == 0) {
    size_t n4 = n >> 2;
    if (i < n4) {
      float4 yv = reinterpret_cast<const float4*>(y)[i];
      uint2 u = __ldg(reinterpret_cast<const uint2*>(x) + i);
      float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      reinterpret_cast<float4*>(y)[i] = make_float4(yv.x + f0.x, yv.y + f0.y, yv.z + f1.x, yv.w + f1.y);
    }
    return;
  }
  if (i < n) y[i] += __bfloat162float(x[i]);
}
inline bool ef2Pair16(int L, int C) {
  static const bool off = getenv("LOCALFOLD_PAIR_F32") != nullptr;
  return !off && FAST && FUSED256 && C == 256 && L >= FUSED256_MIN_TOKENS && fused256Big() && bf16Mma() &&
         !shortPair((size_t)L * L, C);
}
inline void trunkBlocks(float* pair, const float* mask, int L, int C, const std::string& prefix, int from, int to,
                        bool p16In = false, bool p16Out = true, const char* buf = "ef2.p16") {
  if (from >= to) return;
  if (EF2_Z16) {                 // (the pair already bf16: the blocks in place)
    PAIR16 = true;
    for (int b = from; b < to; ++b) trunkBlock(pair, mask, L, C, prefix, b);
    PAIR16 = false;
    return;
  }
  if (!ef2Pair16(L, C)) { for (int b = from; b < to; ++b) trunkBlock(pair, mask, L, C, prefix, b); return; }
  size_t n = (size_t)L * L * C;
  __nv_bfloat16* p16 = scratch<__nv_bfloat16>(buf, n);
  if (!p16In) ef2ToBf16K<<<blocks((n & 3) == 0 ? (n >> 2) : n), 256, 0, STREAM>>>(pair, p16, n);
  PAIR16 = true;
  for (int b = from; b < to; ++b) trunkBlock(reinterpret_cast<float*>(p16), mask, L, C, prefix, b);
  PAIR16 = false;
  if (p16Out) ef2FromBf16K<<<blocks((n & 3) == 0 ? (n >> 2) : n), 256, 0, STREAM>>>(p16, pair, n);
}

inline void foldingTrunk(int T, int C, const float* zInitP, float* z, int loops, bool check,
                         const float* lmZ = nullptr, uint64_t seed = 0, const float* lmHost = nullptr) {
  size_t P = (size_t)T * T;
  float* mask = scratch<float>("trunk.mask", P);
  fillK<<<blocks(P), 256, 0, STREAM>>>(mask, 1.f, P);      // every token is real (the token mask is all ones)
  if (parcaeRecycle()) {
    // the released models (ESMFold2, ESMFold2-Fast): z starts as noise; each pass refines a dropped-out copy of
    // the language model's pair through its own pair-only blocks, injects z_init plus that, LayerNorm'd and
    // projected, into a per-channel decay of z, and runs the trunk; after the last pass the readout and the
    // coda (biohub's modeling_esmfold2.py _run_one_loop and forward)
    if (!zInitP || (!lmZ && !lmHost)) { fprintf(stderr, "the parcae recycle needs z_init and the language model's pair whole\n"); exit(1); }
    // EF2_DETERMINISTIC=1: no dropout and a zero initial state - af3-any-model's reading (its recycle starts from
    // zeros), and with its LM_PAIR_DROPOUT set to 0 a fold the two can compare tensor for tensor
    static const bool deterministic = getenv("EF2_DETERMINISTIC") != nullptr;
    const float p = deterministic ? 0.f : (float)M.meta("meta/lmDropout");
    const int blocksN = (int)M.meta("meta/blocks"), lmBlocks = (int)M.meta("meta/lmEncoderBlocks"),
              codaBlocks = (int)M.meta("meta/codaBlocks");
    if (deterministic) CK(cudaMemsetAsync(z, 0, P * C * 4, STREAM));
    else truncNormalK<<<blocks(P * C), 256, 0, STREAM>>>(z, P * C, sqrtf(2.f / (5.f * C)), seed ^ 0x5eedull);
    const bool p16 = ef2Pair16(T, C);
    const bool p16Lm = p16 && lmBlocks > 0 && !lmHost && C == 256;
    // z between passes as the bf16 pair alone: from the second pass on, z (f32) was always just widened from the blocks'
    // bf16 pair, so the decay reading that pair (decayUpdate16K) computes the same bits - and the widening after each
    // pass's blocks and the decay's f32 traffic go. The language-model encoder then takes a bf16 buffer of its own
    // ("ef2.p16lm"), since z now lives in "ef2.p16" across its pass. The first pass's decay reads the f32 noise as before;
    // the last pass widens for the readout. Byte-identical; LOCALFOLD_EF2_Z16LOOP=0 keeps the widen-each-pass form.
    static const bool zLoopOn = !getenv("LOCALFOLD_EF2_Z16LOOP") || atoi(getenv("LOCALFOLD_EF2_Z16LOOP")) != 0;
    const bool zLoop = zLoopOn && p16Lm && blocksN > 0 && roomFor(P * C * 2, {"ef2.p16lm"});
    const char* lmBuf = zLoop ? "ef2.p16lm" : "ef2.p16";
    __nv_bfloat16* p16Buf = p16 ? scratch<__nv_bfloat16>("ef2.p16", P * C) : nullptr;
    __nv_bfloat16* lmBuf16 = zLoop ? scratch<__nv_bfloat16>(lmBuf, P * C) : p16Buf;
    float* inject = p16Lm ? nullptr : scratch<float>("trunk.inject", P * C);
    size_t chunk = std::min<size_t>(P, ((size_t)64 << 20) / (4 * (size_t)C));
    float* xn = scratch<float>("trunk.xn", chunk * C); float* y = scratch<float>("trunk.y", chunk * C);
    for (int loop = 0; loop < loops; ++loop) {
      if (p16Lm) {
        size_t n = P * C;
        if (p > 0.f) dropoutK<__nv_bfloat16><<<blocks(n), 256, 0, STREAM>>>(lmZ, lmBuf16, n, p, seed, 1000 + loop);
        else ef2ToBf16K<<<blocks((n & 3) == 0 ? (n >> 2) : n), 256, 0, STREAM>>>(lmZ, lmBuf16, n);
        trunkBlocks(nullptr, mask, T, C, "lmEncoder/blocks", 0, lmBlocks, true, false, lmBuf);
      } else {
        if (lmHost) {                                 // (parked in host memory: copied in, then dropped out in place)
          CK(cudaMemcpyAsync(inject, lmHost, P * C * 4, cudaMemcpyHostToDevice, STREAM));
          if (p > 0.f) dropoutK<<<blocks(P * C), 256, 0, STREAM>>>(inject, inject, P * C, p, seed, 1000 + loop);
        } else if (p > 0.f) dropoutK<<<blocks(P * C), 256, 0, STREAM>>>(lmZ, inject, P * C, p, seed, 1000 + loop);
        else CK(cudaMemcpyAsync(inject, lmZ, P * C * 4, cudaMemcpyDeviceToDevice, STREAM));
        trunkBlocks(inject, mask, T, C, "lmEncoder/blocks", 0, lmBlocks);
        addK<<<blocks(P * C), 256, 0, STREAM>>>(inject, zInitP, P * C);
      }
      for (size_t r0 = 0; r0 < P; r0 += chunk) {
        size_t r = std::min(chunk, P - r0);
        // (--fast, the language model's pair bf16: the normed rows f16 into the projection on the f16 tensor cores, where
        // they were f32 rows on TF32 - an approximation at the trunk's own activation precision; LOCALFOLD_EF2_RECYCLE16=0)
        static const bool rec16 = !getenv("LOCALFOLD_EF2_RECYCLE16") || atoi(getenv("LOCALFOLD_EF2_RECYCLE16")) != 0;
        if (p16Lm && rec16) {
          half* xnh = reinterpret_cast<half*>(xn);
          recycleNormBf16K<half><<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(
              lmBuf16 + r0 * C, zInitP + r0 * C, xnh, r, F("recycle/norm/scale"), F("recycle/norm/offset"));
          gemmHPre(xnh, Fh("recycle/projection"), y, r, C, C);
        } else {
          if (p16Lm) {
            recycleNormBf16K<<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(
                lmBuf16 + r0 * C, zInitP + r0 * C, xn, r, F("recycle/norm/scale"), F("recycle/norm/offset"));
          } else {
            layerNorm(inject + r0 * C, xn, r, C, F("recycle/norm/scale"), F("recycle/norm/offset"));
          }
          gemm(xn, F("recycle/projection"), y, r, C, C);
        }
        size_t rc = r * C;
        if (zLoop && loop > 0)
          decayUpdate16K<<<blocks(rc), 256, 0, STREAM>>>(p16Buf + r0 * C, y, F("recycle/decay"), r, C);
        else
          decayUpdateK<<<blocks((C & 3) == 0 ? (rc >> 2) : rc), 256, 0, STREAM>>>(
              z + r0 * C, y, F("recycle/decay"), r, C, (p16 && blocksN > 0) ? p16Buf + r0 * C : nullptr);
      }
      trunkBlocks(z, mask, T, C, "blocks", 0, blocksN, p16 && blocksN > 0, !zLoop || loop == loops - 1);
    }
    auto dumpPair = [&](const char* env) {             // (comparison aids: the pair at a seam, raw float32)
      if (!getenv(env)) return;
      std::vector<float> h(P * C); CK(cudaMemcpy(h.data(), z, P * C * 4, cudaMemcpyDeviceToHost));
      FILE* f = fopen(getenv(env), "wb"); fwrite(h.data(), 4, h.size(), f); fclose(f);
    };
    dumpPair("EF2_SAVE_PRE_READOUT");
    const bool p16Coda = p16 && codaBlocks > 0 && !getenv("EF2_SAVE_PRE_CODA");
    for (size_t r0 = 0; r0 < P; r0 += chunk) {          // the readout, a chunk of rows at a time, in place
      size_t r = std::min(chunk, P - r0);
      gemm(z + r0 * C, F("readout"), y, r, C, C);
      if (p16Coda) {
        size_t rc = r * C;
        ef2ToBf16K<<<blocks((rc & 3) == 0 ? (rc >> 2) : rc), 256, 0, STREAM>>>(y, p16Buf + r0 * C, rc);
      } else {
        CK(cudaMemcpyAsync(z + r0 * C, y, r * C * 4, cudaMemcpyDeviceToDevice, STREAM));
      }
    }
    dumpPair("EF2_SAVE_PRE_CODA");
    trunkBlocks(z, mask, T, C, "coda/blocks", 0, codaBlocks, p16Coda, true);
    return;
  }
  CK(cudaMemsetAsync(z, 0, P * C * (EF2_Z16 ? 2 : 4), STREAM));
  size_t chunk = std::min<size_t>(P, ((size_t)64 << 20) / (4 * (size_t)C));   // the recycle row by row, 64 MB at a time
  float* xn = scratch<float>("trunk.xn", chunk * C);
  float* zc = EF2_Z16 ? scratch<float>("trunk.zc", chunk * C) : nullptr;      // (a bf16 z's rows, widened)
  __nv_bfloat16* z16 = reinterpret_cast<__nv_bfloat16*>(z);
  int blocksN = (int)M.meta("meta/blocks");
  for (int loop = 0; loop < loops; ++loop) {
    for (size_t r0 = 0; r0 < P; r0 += chunk) {
      size_t r = std::min(chunk, P - r0);
      if (EF2_Z16) {
        ef2FromBf16K<<<blocks(r * C), 256, 0, STREAM>>>(z16 + r0 * C, zc, r * C);
        layerNorm(zc, xn, r, C, F("recycle/norm/scale"), F("recycle/norm/offset"));
        gemm(xn, F("recycle/projection"), zc, r, C, C);
        ef2ToBf16K<<<blocks(r * C), 256, 0, STREAM>>>(zc, z16 + r0 * C, r * C);
        continue;
      }
      if (FAST && !check) {
        half* xnh = reinterpret_cast<half*>(xn);
        layerNorm<half>(z + r0 * C, xnh, r, C, F("recycle/norm/scale"), F("recycle/norm/offset"));
        gemmHPre(xnh, Fh("recycle/projection"), z + r0 * C, r, C, C);
      } else {
        layerNorm(z + r0 * C, xn, r, C, F("recycle/norm/scale"), F("recycle/norm/offset"));
        gemm(xn, F("recycle/projection"), z + r0 * C, r, C, C);
      }
    }
    if (zInitP && EF2_Z16) { fprintf(stderr, "a bf16 trunk pair takes the streamed z_init\n"); exit(1); }
    if (zInitP) addK<<<blocks(P * C), 256, 0, STREAM>>>(z, zInitP, P * C);
    else zInitAddStreamed(z, T, C);
    if (check) checkOracle(("trunk pass " + std::to_string(loop) + " in").c_str(), z, P * C, "o/loop" + std::to_string(loop) + "/in");
    // (a CUDA graph of the 24 blocks, replayed for passes after the first, measured no faster: 453
    // against 455 ms of trunk at 261 tokens; the GPU is busy, the launches are not the cost)
    if (check) for (int b = 0; b < blocksN; ++b) trunkBlock(z, mask, T, C, "blocks", b);   // (an oracle reads f32)
    else trunkBlocks(z, mask, T, C, "blocks", 0, blocksN);
    if (check) checkOracle(("trunk pass " + std::to_string(loop) + " out").c_str(), z, P * C, "o/loop" + std::to_string(loop) + "/out");
    if (getenv("EF2_PASS_TIMES")) {
      static auto t0 = std::chrono::steady_clock::now();
      CK(cudaStreamSynchronize(STREAM));
      printf("    pass %d done at %.1f ms\n", loop, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
  }
}

// the distogram's bias on (z + z^T) W: the export's, or af3-any-model's half_logits bias (f/distogram/halfBias), which
// AF3 adds to each side of half + half^T - so twice - doubled once here (a derived weight, forgotten with the others)
inline const float* distogramBias() {
  if (!M.has("f/distogram/halfBias") || M.meta("f/distogram/halfBias") == 0) return F("distogram/bias");
  static float* doubled = nullptr;
  static const bool hook = (FORGET_HOOKS.push_back([] { if (doubled) CK(cudaFree(doubled)); doubled = nullptr; }), true);
  (void)hook;
  if (!doubled) {
    const int n = (int)dimOf("f/distogram/bias", 0);
    CK(cudaMalloc(&doubled, n * sizeof(float)));
    CK(cudaMemcpyAsync(doubled, F("distogram/bias"), n * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
    const float two = 2.f;
    CB(cublasSscal(H, n, &two, doubled, 1));
  }
  return doubled;
}
inline void distogram(const float* z, int T, int C, float* logits) {
  size_t P = (size_t)T * T; int Bn = (int)dimOf("f/distogram/weights", 1);
  float* zs = scratch<float>("dg.sym", P * C);
  symmetriseK<<<blocks(P * C), 256, 0, STREAM>>>(z, zs, T, C);
  gemm(zs, F("distogram/weights"), logits, P, C, Bn);
  addBias(logits, distogramBias(), P, Bn);
}
