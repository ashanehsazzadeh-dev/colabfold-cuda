// glu80.cuh - the pair transition's widening at ANY width a multiple of 64, on Ampere-class MMAs (sm_80 on): gated = silu(LN(x) W1a) *
// (LN(x) W1b), [rows, I], from a f32 or bf16 pair. The fused kernels in fused256.cuh / fusedtransition.cuh hold a normalised row
// whole and are instantiated per width (128, 256, 384, 512); a width between them (Mol-1's 448) fell to three unfused passes and a
// [rows, 2I] widening in memory. Here the rows' statistics come first, from a pass of their own, and the kernel normalises each row as
// it stages it - (x - mean) rstd, rounded to f16 - against gamma W1 (f16): LN(x) W1 = ((x - mean) rstd) (gamma W1) + beta W1. Nothing
// holds a row whole, so the K loop is a runtime count of 32-channel chunks and one kernel takes every width. (The mean taken out BEFORE
// the rounding, not folded into the epilogue as glu90.cuh does on a bf16 pair: from the raw values in bf16, a row whose mean is several
// of its deviations loses most of its precision - Mol-1's 5CAJ pLDDT 92.24 against 91.94 that way.)
//
// A block is 8 warps over a 128-row x 128-column tile, a warp 32 rows x 64 columns: 32 columns of W1a and the matching 32 of W1b (the
// weight's column order here), so a thread holds a and b for the same hidden element. Operands staged through registers,
// double-buffered in shared memory, mma.sync m16n8k16 f16.
#pragma once
#include <cuda_bf16.h>

namespace glu80 {
constexpr int BM = 128, BN = 128, BK = 32, LDS = BK + 8, NTHR = 256;
constexpr int SMEM = 2 * (BM + BN) * LDS * 2;          // two stages of the [rows][k] and [columns][k] tiles, f16: 40 KB

#define G80_DEVI __device__ __forceinline__
G80_DEVI uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
G80_DEVI void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
G80_DEVI void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1; __trap();     // (launched only from compute capability 8.0: use())
#endif
}
G80_DEVI uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&v);
}
G80_DEVI float sigm(float g) { return 1.f / (1.f + __expf(-g)); }

G80_DEVI uint32_t pack_h2(float lo, float hi) { __half2 v = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&v); }
// a pair row's 8 channels as floats: from bf16 or f32
G80_DEVI void ld8(const __nv_bfloat16* p, float (&v)[8]) {
  const uint4 u = *reinterpret_cast<const uint4*>(p);
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) { v[2 * i] = __uint_as_float(w[i] << 16); v[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u); }
}
G80_DEVI void ld8(const float* p, float (&v)[8]) {
  const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}
template <class OT> G80_DEVI uint32_t pack2(float lo, float hi);
template <> G80_DEVI uint32_t pack2<__nv_bfloat16>(float lo, float hi) { return pack_bf16(lo, hi); }
template <> G80_DEVI uint32_t pack2<half>(float lo, float hi) { return pack_h2(lo, hi); }

// x [rows][C] (PT: f32 or bf16), wt [2I][C] gamma W1 f16 in the kernel's column order, st [rows] (mean, rstd), bs [2I] beta W1;
// out [rows][I]
template <class PT, class OT>
__global__ void __launch_bounds__(NTHR, 2) upK(const PT* __restrict__ x, const half* __restrict__ wt, const float2* __restrict__ st,
                                               const float* __restrict__ bs, OT* __restrict__ out, long long rows, int C, int I) {
  extern __shared__ __align__(16) uint8_t smem[];
  half* sA = reinterpret_cast<half*>(smem);                                   // [2][BM][LDS]
  half* sB = sA + 2 * BM * LDS;                                               // [2][BN][LDS]
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, wm = warp % 4, wn = warp / 4;
  const long long m0 = (long long)blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  // a thread's 8-channel pieces of each tile: piece tid + NTHR p is row (piece / PR), channels 8 (piece % PR)
  constexpr int PR = BK / 8, NP = BM * PR / NTHR;
  static_assert(BM == BN && BM * PR % NTHR == 0, "glu80 staging");
  // the rows' statistics, for normalising them as they are staged
  float2 rs[NP];
#pragma unroll
  for (int p = 0; p < NP; ++p) {
    const long long r = m0 + (tid + NTHR * p) / PR;
    rs[p] = r < rows ? st[r] : make_float2(0.f, 0.f);
  }
  uint4 ra[NP], rb[NP];
  auto load = [&](int k0) {
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const int piece = tid + NTHR * p, lr = piece / PR, lc = 8 * (piece % PR);
      const long long r = m0 + lr;
      if (r < rows) {
        float v[8];
        ld8(x + r * C + k0 + lc, v);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = (v[i] - rs[p].x) * rs[p].y;
        ra[p] = make_uint4(pack_h2(v[0], v[1]), pack_h2(v[2], v[3]), pack_h2(v[4], v[5]), pack_h2(v[6], v[7]));
      } else {
        ra[p] = make_uint4(0, 0, 0, 0);
      }
      rb[p] = *reinterpret_cast<const uint4*>(wt + (size_t)(n0 + lr) * C + k0 + lc);
    }
  };
  auto store = [&](int buf) {
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const int piece = tid + NTHR * p, lr = piece / PR, lc = 8 * (piece % PR);
      *reinterpret_cast<uint4*>(sA + (buf * BM + lr) * LDS + lc) = ra[p];
      *reinterpret_cast<uint4*>(sB + (buf * BN + lr) * LDS + lc) = rb[p];
    }
  };
  float acc[2][8][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;
  const int kc = C / BK;
  load(0); store(0); __syncthreads();
  for (int k = 0; k < kc; ++k) {
    const int buf = k & 1;
    if (k + 1 < kc) load((k + 1) * BK);          // the next chunk in flight under this one's MMAs
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      uint32_t a[2][4];
#pragma unroll
      for (int i = 0; i < 2; ++i)
        ldsm4(a[i], su32(sA + (buf * BM + wm * 32 + i * 16 + (lane % 16)) * LDS + kk + (lane / 16) * 8));
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {           // two n8 tiles a ldmatrix: rows (lane % 8) + 8 (lane / 16), k half (lane / 8) % 2
        uint32_t b[4];
        ldsm4(b, su32(sB + (buf * BN + wn * 64 + jj * 16 + (lane % 8) + 8 * (lane / 16)) * LDS + kk + ((lane / 8) % 2) * 8));
#pragma unroll
        for (int i = 0; i < 2; ++i) { mma(acc[i][2 * jj], a[i], b[0], b[1]); mma(acc[i][2 * jj + 1], a[i], b[2], b[3]); }
      }
    }
    if (k + 1 < kc) { store(buf ^ 1); }
    __syncthreads();
  }
  // the epilogue: n8 tiles 0-3 the a columns, 4-7 their b; rows g and g + 8 of each m16, columns 2 (lane % 4) and + 1
  const int g = lane / 4, q = 2 * (lane % 4);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const long long r0 = m0 + wm * 32 + i * 16 + g;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int na = n0 + wn * 64 + j * 8 + q, nb = na + 32;
      const float2 ba = *reinterpret_cast<const float2*>(bs + na), bb = *reinterpret_cast<const float2*>(bs + nb);
      float h[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float ya = acc[i][j][e] + ((e & 1) ? ba.y : ba.x), yb = acc[i][j + 4][e] + ((e & 1) ? bb.y : bb.x);
        h[e] = ya * sigm(ya) * yb;
      }
      const int hc = blockIdx.x * (BN / 2) + wn * 32 + j * 8 + q;
      if (r0 < rows) *reinterpret_cast<uint32_t*>(out + r0 * I + hc) = pack2<OT>(h[0], h[1]);
      if (r0 + 8 < rows) *reinterpret_cast<uint32_t*>(out + (r0 + 8) * I + hc) = pack2<OT>(h[2], h[3]);
    }
  }
}

// the rows' LayerNorm statistics, (mean, rstd): a warp a row, any C a multiple of 8 (two passes over the row, the second from L1)
template <class PT>
__global__ void rowStatsK(const PT* __restrict__ x, float2* __restrict__ st, long long rows, int C, float eps) {
  const long long row = (long long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int l = threadIdx.x % 32;
  if (row >= rows) return;
  const PT* xr = x + row * C;
  auto f = [](PT v) { return (float)v; };
  float s = 0.f;
  for (int c = l; c < C; c += 32) s += f(xr[c]);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mean = s / C;
  float q = 0.f;
  for (int c = l; c < C; c += 32) { const float d = f(xr[c]) - mean; q += d * d; }
  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
  if (l == 0) st[row] = make_float2(mean, rsqrtf(q / C + eps));
}

// gamma W1 f16 in the kernel's column order and beta W1: a thread an output column. Column n: tile n / 128, warp column (n % 128) / 64,
// then 32 of W1a and the matching 32 of W1b
__global__ void foldK(const half* __restrict__ W1, const float* __restrict__ gamma, const float* __restrict__ beta, int C, int I,
                      half* __restrict__ wt, float* __restrict__ bs) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= 2 * I) return;
  const int tile = n / BN, wcol = (n % BN) / 64, r = n % 64;
  const int h = tile * (BN / 2) + wcol * 32 + (r % 32);
  const int col = r < 32 ? h : I + h;            // W1 [C][2I]: the a (silu) half, then b
  float sb = 0.f;
  for (int k = 0; k < C; ++k) {
    const float wv = __half2float(W1[(size_t)k * 2 * I + col]);
    wt[(size_t)n * C + k] = __float2half(gamma[k] * wv);
    sb += beta[k] * wv;
  }
  bs[n] = sb;
}

// Where it runs: where it was measured to beat the unfused passes it replaces - Blackwell's sm_12x (an RTX PRO 6000: Mol-1 at 512
// tokens 4.94 -> 4.74 s, on 5CAJ 1.78 -> 1.66 s, its 5CAJ structure 0.002 A from the old one). NOT the A100, where its main loop
// (registers staging the normalised rows, one chunk in flight) loses to CUTLASS's GEMM more than the fusion saves: 6.08 -> 6.46 s,
// and 6.78 with 64-channel chunks
inline bool use(int C, int I) {
  static const bool blackwell = ccMajor() == 12;
  return blackwell && C % 64 == 0 && I % 64 == 0;
}

struct Folded { half* w; float* bs; };
inline Folded folded(const std::string& pre, int C, int I) {
  static LF_TLS std::map<std::string, Folded> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) { CK(cudaFreeAsync(kv.second.w, STREAM)); CK(cudaFreeAsync(kv.second.bs, STREAM)); }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(pre);
  if (it != cache.end()) return it->second;
  Folded f{poolAllocT<half>((size_t)2 * I * C), poolAllocT<float>((size_t)2 * I)};
  foldK<<<(unsigned)((2 * I + 127) / 128), 128, 0, STREAM>>>(Wh(pre + ".transition1"), W(pre + ".inputLayerNormScale"),
                                                               W(pre + ".inputLayerNormOffset"), C, I, f.w, f.bs);
  return cache[pre] = f;
}

// gated [rows][I] (OT) = silu(LN(x) W1a) * (LN(x) W1b), x the pair's rows [rows][C] (PT)
template <class PT, class OT>
inline void up(const PT* x, size_t rows, int C, int I, const std::string& pre, OT* gated) {
  const Folded f = folded(pre, C, I);
  float2* st = scratch<float2>("glu80.stats", rows);
  rowStatsK<PT><<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(x, st, (long long)rows, C, 1e-5f);
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(upK<PT, OT>, (size_t)SMEM, "glu80::upK"); attr = true; }
  upK<PT, OT><<<dim3((unsigned)(2 * I / BN), (unsigned)((rows + BM - 1) / BM)), NTHR, SMEM, STREAM>>>(x, f.w, st, f.bs, gated,
                                                                                                    (long long)rows, C, I);
}
}  // namespace glu80
