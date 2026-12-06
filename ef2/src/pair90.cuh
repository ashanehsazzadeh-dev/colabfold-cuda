// pair90.cuh - ESMFold2's pair transition and the triangle's output kernel on Hopper (sm_90a), beside triin90.cuh's input kernel.
//
// transIn90K: pair += W2 (silu(x W1a) * (x W1b)), x = LN(pair), hidden 1,024 - in one kernel: a 128-row tile LayerNormed into a shared
//   f16 tile, then per 64-wide slice of the hidden layer the two up-projections (wgmma, both operands in shared memory), silu * gate in
//   registers - which ARE the next product's A fragments - and the down projection accumulated over the slices in registers (wgmma
//   m64n256, A from registers): the [rows, 1,024] hidden activation never leaves the multiprocessor. A producer warpgroup streams the
//   weight slices (W1a_j, W1b_j, W2_j: 32 KB each) through a 5-slot ring.
// triOut90K: pair += (LN_centre(prod) W_out) * sigmoid(t2) - the product tile (channel-major planes) by TMA, ldmatrix.trans into the A
//   fragments, the centre LayerNorm in registers, wgmma against W_out resident in shared memory, the gate and the residual in the epilogue.
// Both: persistent CTAs of three warpgroups (one producer, two consumers of 64 rows each), the pair bf16 (PAIR16) or f32.
// The design follows biohub's esm 3.5.1 "fast" Hopper kernels (opt_core's transition and trimul_native output kernel).
#pragma once
#include "triin90.cuh"

namespace tri90 {
constexpr int TI = 1024, BH = 64, NHC = TI / BH;                    // hidden width, its slices
constexpr int T_BM = 128, T_SLOT = 32768, T_NSLOT = 5;
constexpr int T_SMEM = T_BM * CZ * 2 + T_NSLOT * T_SLOT + 2 * CZ * 4 + 128;
static_assert(T_SMEM <= 232448, "transition shared memory");
constexpr int O_SMEM = 2 * 64 * CZ * 2 + CZ * CZ * 2 + 2 * CZ * 4 + 128;   // the product tile, W_out resident, the centre norm's affine
static_assert(O_SMEM <= 232448, "output kernel shared memory");

struct TParams { CUtensorMap tm_w1, tm_w2; const void* x; const float* gamma; const float* beta; long long P; int num_tiles; float eps; };
struct OParams { CUtensorMap tm_x, tm_wo; const half* t2; void* pair; const float* gamma; const float* beta; int L, Lp, tiles_j, num_tiles; float eps; };

#if LF_TRI90
T90_DEVI void sts128(uint32_t a, uint4 v) { asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
T90_DEVI void ldsm_x4_t(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
T90_DEVI float silu(float a) { return a * sigm(a); }
// one pair row's two channels at (row, col): bf16x2 or f32x2, and back
template <bool ZB> T90_DEVI float2 ldPair2(const void* p, size_t i) {
  if constexpr (ZB) { uint32_t u = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const __nv_bfloat16*>(p) + i); return make_float2(bflo(u), bfhi(u)); }
  else return *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(p) + i);
}
template <bool ZB> T90_DEVI void stPair2(void* p, size_t i, float2 v) {
  if constexpr (ZB) *reinterpret_cast<uint32_t*>(reinterpret_cast<__nv_bfloat16*>(p) + i) = pack_bf16(v.x, v.y);
  else *reinterpret_cast<float2*>(reinterpret_cast<float*>(p) + i) = v;
}
#endif

template <bool ZB>
__global__ void __launch_bounds__(NTHR, 1) transIn90K(const __grid_constant__ TParams p) {
#if LF_TRI90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                     // [128 rows][256] f16 as 4 slabs of [128 rows][64 ch], 128-byte swizzled rows
  uint8_t* sW = smem + T_BM * CZ * 2;
  float* sG = reinterpret_cast<float*>(sW + T_NSLOT * T_SLOT);
  float* sB = sG + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + CZ);
  uint64_t *wFull = bars, *wEmpty = bars + T_NSLOT;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < CZ; i += NTHR) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    for (int s = 0; s < T_NSLOT; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    fence_barrier_init();
    prefetch_map(&p.tm_w1); prefetch_map(&p.tm_w2);
  }
  __syncthreads();
  if (wg == 0) {                                          // ---- producer: W1a_j, W1b_j, W2_j for every slice of every tile
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      const uint32_t total = (uint32_t)nIter * NHC * 3;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w % T_NSLOT; const uint32_t u = w / T_NSLOT;
        if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
        mbar_expect(wFull + s, T_SLOT);
        const int j = (w / 3) % NHC, h = w % 3;
        uint8_t* dst = sW + s * T_SLOT;
        if (h < 2) {                                      // [64 hidden (n)][256 ch (k)] as 4 chunks of 64 k
#pragma unroll
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(dst + kc * 8192, &p.tm_w1, wFull + s, 64 * kc, h * TI + 64 * j, 0);
        } else {
          tma_load_3d(dst, &p.tm_w2, wFull + s, 64 * j, 0, 0);   // [256 ch (n)][64 hidden (k)]
        }
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW), xa = sX_u + (uint32_t)(cw * 8192);
  const int bar = 1 + cw;
  float gm[8], bt[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) { gm[e] = sG[8 * lane + e]; bt[e] = sB[8 * lane + e]; }
  uint32_t w = 0;
  for (int t = 0; t < nIter; ++t) {
    const long long row0 = ((long long)blockIdx.x + (long long)t * gridDim.x) * T_BM;
    // ---- LayerNorm of this warp's 16 rows (a row a warp pass: 8 channels a lane), into the f16 tile
#pragma unroll 1
    for (int r4 = 0; r4 < 16; r4 += 4) {
      float v[4][8];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const long long row = row0 + 64 * cw + 16 * wiw + r4 + u;
        if (row < p.P) {
          if constexpr (ZB) {
            const uint4 x = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.x) + row * CZ + 8 * lane);
            v[u][0] = bflo(x.x); v[u][1] = bfhi(x.x); v[u][2] = bflo(x.y); v[u][3] = bfhi(x.y);
            v[u][4] = bflo(x.z); v[u][5] = bfhi(x.z); v[u][6] = bflo(x.w); v[u][7] = bfhi(x.w);
          } else {
            const float4 a = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p.x) + row * CZ + 8 * lane);
            const float4 b = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p.x) + row * CZ + 8 * lane + 4);
            v[u][0] = a.x; v[u][1] = a.y; v[u][2] = a.z; v[u][3] = a.w; v[u][4] = b.x; v[u][5] = b.y; v[u][6] = b.z; v[u][7] = b.w;
          }
        } else {
#pragma unroll
          for (int e = 0; e < 8; ++e) v[u][e] = 0.f;
        }
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) s += v[u][e];
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float mean = s * (1.f / CZ);
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float d = v[u][e] - mean; ss = fmaf(d, d, ss); }
#pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float r = rsqrtf_(ss * (1.f / CZ) + p.eps);
        uint4 h;
        h.x = pack_h2(fmaf((v[u][0] - mean) * r, gm[0], bt[0]), fmaf((v[u][1] - mean) * r, gm[1], bt[1]));
        h.y = pack_h2(fmaf((v[u][2] - mean) * r, gm[2], bt[2]), fmaf((v[u][3] - mean) * r, gm[3], bt[3]));
        h.z = pack_h2(fmaf((v[u][4] - mean) * r, gm[4], bt[4]), fmaf((v[u][5] - mean) * r, gm[5], bt[5]));
        h.w = pack_h2(fmaf((v[u][6] - mean) * r, gm[6], bt[6]), fmaf((v[u][7] - mean) * r, gm[7], bt[7]));
        const int trow = 64 * cw + 16 * wiw + r4 + u;     // channels 8 lane .. +7: slab lane / 8, 16-byte granule lane % 8
        sts128(sX_u + (uint32_t)(lane >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((lane & 7) * 16)), h);
      }
    }
    fence_proxy_async();                                  // the tile's generic-proxy writes before the async proxy's (wgmma) reads
    named_bar_sync(bar, 128);
    float out[128], a[32], b[32];
#pragma unroll
    for (int e = 0; e < 128; ++e) out[e] = 0.f;            // (every accumulator defined before the pipeline, never inside it: ptxas
    fence_regs(out);                                       //  serialises every wgmma of a kernel that does)
#pragma unroll 1
    for (int j = 0; j < NHC; ++j, w += 3) {
      const int s1 = w % T_NSLOT, s2 = (w + 1) % T_NSLOT, s3 = (w + 2) % T_NSLOT;
      const uint32_t w1 = sW_u + s1 * T_SLOT, w2 = sW_u + s2 * T_SLOT, w3 = sW_u + s3 * T_SLOT;
#pragma unroll
      for (int e = 0; e < 32; ++e) { a[e] = 0.f; b[e] = 0.f; }
      fence_regs(a); fence_regs(b);
      mbar_wait(wFull + s1, (w / T_NSLOT) & 1);
      wgmma_fence();
#pragma unroll
      for (int ks = 0; ks < KS; ++ks)
        wgmma_ss_n64(a, smem_desc(xa + (ks >> 2) * 16384 + (ks & 3) * 32), smem_desc(w1 + (ks >> 2) * 8192 + (ks & 3) * 32), ks > 0);
      wgmma_commit();                                     // (a's chain its own group: silu(a) runs under b's)
      mbar_wait(wFull + s2, ((w + 1) / T_NSLOT) & 1);
      wgmma_fence();
#pragma unroll
      for (int ks = 0; ks < KS; ++ks)
        wgmma_ss_n64(b, smem_desc(xa + (ks >> 2) * 16384 + (ks & 3) * 32), smem_desc(w2 + (ks >> 2) * 8192 + (ks & 3) * 32), ks > 0);
      wgmma_commit();
      wgmma_wait1();                                      // a retired (and the previous slice's down projection before it)
      fence_regs(a);
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + s1); if (j > 0) mbar_arrive(wEmpty + (w - 1) % T_NSLOT); }
      // silu(a) under b's chain, held in the fragment registers (fp32 pairs would redefine wgmma accumulators: ptxas then serialises
      // every wgmma of the kernel), times b once b has retired: the m64k64 A fragment (k-step s: columns 16 s .. 16 s + 15)
      float sl[32];
#pragma unroll
      for (int e = 0; e < 32; ++e) sl[e] = silu(a[e]);
      wgmma_wait0();
      fence_regs(b);
      __syncwarp();
      if (lane == 0) mbar_arrive(wEmpty + s2);
      uint32_t hf[4][4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int c0 = 2 * s, c1 = 2 * s + 1;
        hf[s][0] = pack_h2(sl[4 * c0 + 0] * b[4 * c0 + 0], sl[4 * c0 + 1] * b[4 * c0 + 1]);
        hf[s][1] = pack_h2(sl[4 * c0 + 2] * b[4 * c0 + 2], sl[4 * c0 + 3] * b[4 * c0 + 3]);
        hf[s][2] = pack_h2(sl[4 * c1 + 0] * b[4 * c1 + 0], sl[4 * c1 + 1] * b[4 * c1 + 1]);
        hf[s][3] = pack_h2(sl[4 * c1 + 2] * b[4 * c1 + 2], sl[4 * c1 + 3] * b[4 * c1 + 3]);
      }
      mbar_wait(wFull + s3, ((w + 2) / T_NSLOT) & 1);
      wgmma_fence();
#pragma unroll
      for (int s = 0; s < 4; ++s) wgmma_rs_n256(out, hf[s], smem_desc(w3 + s * 32), 1);
      wgmma_commit();
#pragma unroll
      for (int s = 0; s < 4; ++s) fence_regs(hf[s]);
    }
    wgmma_wait0();
    fence_regs(out);
    __syncwarp();
    if (lane == 0) mbar_arrive(wEmpty + (w - 1) % T_NSLOT);
    // ---- the residual: rows g and g + 8 of this warp's 16, columns 8 c + 2 q (+1)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const long long row = row0 + 64 * cw + 16 * wiw + g + 8 * hr;
      if (row < p.P) {
#pragma unroll
        for (int c = 0; c < 32; ++c) {
          const size_t i = (size_t)row * CZ + 8 * c + 2 * q;
          float2 x = ldPair2<ZB>(p.x, i);
          x.x += out[4 * c + 2 * hr]; x.y += out[4 * c + 2 * hr + 1];
          stPair2<ZB>(const_cast<void*>(p.x), i, x);
        }
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

template <bool ZB>
__global__ void __launch_bounds__(NTHR, 1) triOut90K(const __grid_constant__ OParams p) {
#if LF_TRI90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                     // per consumer warpgroup: [256 ch][64 tok] bf16 as 4 boxes of [64 ch][64 tok] (8 KB)
  uint8_t* sWo = smem + 2 * 64 * CZ * 2;                  // W_out [256 (n)][256 (k)] f16: block nb's 4 chunks of [64 n][64 k] at nb * 32 KB
  float* sG = reinterpret_cast<float*>(sWo + CZ * CZ * 2);
  float* sB = sG + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + CZ);
  uint64_t *xFull = bars, *xEmpty = bars + 1, *wBar = bars + 2;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < CZ; i += NTHR) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    mbar_init(xFull, 1); mbar_init(xEmpty, 4 * NCWG); mbar_init(wBar, 1);
    fence_barrier_init();
    prefetch_map(&p.tm_x); prefetch_map(&p.tm_wo);
  }
  __syncthreads();
  if (wg == 0) {
    setmaxnreg_dec<40>();
    if (warp == 0 && lane == 0 && nIter > 0) {
      mbar_expect(wBar, CZ * CZ * 2);
      for (int nb = 0; nb < 4; ++nb)
        for (int kc = 0; kc < 4; ++kc) tma_load_3d(sWo + nb * 32768 + kc * 8192, &p.tm_wo, wBar, 64 * kc, 64 * nb, 0);
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        if (it > 0) mbar_wait(xEmpty, (it - 1) & 1);
        const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
        mbar_expect(xFull, 2 * 64 * CZ * 2);
        for (int c = 0; c < NCWG; ++c)
          for (int cb = 0; cb < 4; ++cb) tma_load_3d(sX + c * 32768 + cb * 8192, &p.tm_x, xFull, j0, i0 + c, 64 * cb);
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<232>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3, m = lane >> 3, r8 = lane & 7;
  const uint32_t xb = smem_u32(sX) + (uint32_t)(cw * 32768), wo = smem_u32(sWo);
  if (nIter > 0) mbar_wait(wBar, 0);
  for (int t = 0; t < nIter; ++t) {
    const int tile = (int)blockIdx.x + t * (int)gridDim.x;
    const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
    const int i = i0 + cw, jA = j0 + 16 * wiw + g, jB = jA + 8;
    const bool vA = i < p.L && jA < p.L, vB = i < p.L && jB < p.L;
    mbar_wait(xFull, t & 1);
    uint32_t fa[KS][4];                                   // tokens (rows) x channels (k): the tile transposed by ldmatrix.trans
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int ch = 16 * ks + 8 * (m >> 1) + r8;
      ldsm_x4_t(fa[ks], xb + (uint32_t)(ch >> 6) * 8192u + swz128((uint32_t)(ch & 63), (uint32_t)((2 * wiw + (m & 1)) * 16)));
    }
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) mbar_arrive(xEmpty);
    ln_regs(fa, sG, sB, lane, p.eps);
    const size_t padA = (size_t)i * p.Lp + jA, padB = (size_t)i * p.Lp + jB, prA = (size_t)i * p.L + jA, prB = (size_t)i * p.L + jB;
#pragma unroll 1
    for (int nb = 0; nb < 4; ++nb) {
      float acc[32];
      wgmma_fence();
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) wgmma_rs_n64d(acc, fa[ks], smem_desc(wo + nb * 32768 + (ks >> 2) * 8192 + (ks & 3) * 32), ks > 0);
      wgmma_commit();
      uint32_t gA[8], gB[8];                              // the gate and the residual, loaded under the MMAs
      float2 xA[8], xB[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const int col = 64 * nb + 8 * c + 2 * q;
        if (vA) { gA[c] = *reinterpret_cast<const uint32_t*>(p.t2 + padA * CZ + col); xA[c] = ldPair2<ZB>(p.pair, prA * CZ + col); }
        if (vB) { gB[c] = *reinterpret_cast<const uint32_t*>(p.t2 + padB * CZ + col); xB[c] = ldPair2<ZB>(p.pair, prB * CZ + col); }
      }
      wgmma_wait0();
      fence_regs(acc);
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const int col = 64 * nb + 8 * c + 2 * q;
        if (vA) {
          const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gA[c]));
          xA[c].x += acc[4 * c + 0] * sigm(gf.x); xA[c].y += acc[4 * c + 1] * sigm(gf.y);
          stPair2<ZB>(p.pair, prA * CZ + col, xA[c]);
        }
        if (vB) {
          const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gB[c]));
          xB[c].x += acc[4 * c + 2] * sigm(gf.x); xB[c].y += acc[4 * c + 3] * sigm(gf.y);
          stPair2<ZB>(p.pair, prB * CZ + col, xB[c]);
        }
      }
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

__global__ void transposeHK(const half* __restrict__ in, int R, int C, half* __restrict__ out) {   // out[c][r] = in[r][c]
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= (size_t)R * C) return;
  const size_t c = e / R, r = e % R;
  out[e] = in[r * C + c];
}
inline half* transposed(const half* in, int R, int C) {
  half* out = wpool<half>((size_t)R * C);
  transposeHK<<<(unsigned)(((size_t)R * C + 255) / 256), 256, 0, STREAM>>>(in, R, C, out);
  return out;
}
inline int smCount() { static const int s = [] { int d, n; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n; }(); return s; }

// ---------------------------------------------------------------- host: the pair transition, from 256 x 256 rows on Hopper
inline bool useTrans(size_t P, int I) { static const bool hopper = ccOf() == 90; return hopper && I == TI && P >= (size_t)256 * 256; }
inline void transition(float* pair, size_t P, const std::string& Tn) {
  static std::map<std::string, std::pair<half*, half*>> packed;
  static const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
  (void)hook;
  auto& wp = packed[Tn];
  if (!wp.first) wp = { transposed(Fh(Tn + "transition1"), CZ, 2 * TI), transposed(Fh(Tn + "transition2"), TI, CZ) };   // [2I][C], [C][I]
  using tc5a::map3;
  TParams p;
  p.tm_w1 = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wp.first, {(uint64_t)CZ, (uint64_t)2 * TI, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * TI * CZ * 2},
                 {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w2 = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wp.second, {(uint64_t)TI, (uint64_t)CZ, 1}, {(uint64_t)TI * 2, (uint64_t)CZ * TI * 2},
                 {64, 256, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.x = pair; p.gamma = F(Tn + "inputLayerNormScale"); p.beta = F(Tn + "inputLayerNormOffset");
  p.P = (long long)P; p.num_tiles = (int)((P + T_BM - 1) / T_BM); p.eps = 1e-5f;
  const unsigned grid = (unsigned)std::min(p.num_tiles, smCount());
  auto launch = [&](auto kernel) {
    static std::set<const void*> attrs;
    if (attrs.insert((const void*)kernel).second) smemAttrNamed(kernel, (size_t)T_SMEM, "tri90::transIn90K");
    kernel<<<grid, NTHR, T_SMEM, STREAM>>>(p);
  };
  if (PAIR16) launch(transIn90K<true>); else launch(transIn90K<false>);
}
// ---------------------------------------------------------------- host: the triangle's output kernel (prod: [CZ][Lp][Lp] bf16; t2 [Lp Lp][CZ])
inline void triOut(const __nv_bfloat16* prod, const half* t2, float* pair, int L, int Lp, const std::string& Tn) {
  static std::map<std::string, half*> packed;
  static const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
  (void)hook;
  half*& wo = packed[Tn];
  if (!wo) wo = transposed(Fh(Tn + "outputProjection"), CZ, CZ);   // [n][k]
  using tc5a::map3;
  const uint64_t NP = (uint64_t)Lp;
  OParams p;
  p.tm_x = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, {NP, NP, (uint64_t)CZ}, {NP * 2, NP * NP * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_wo = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wo, {(uint64_t)CZ, (uint64_t)CZ, 1}, {(uint64_t)CZ * 2, (uint64_t)CZ * CZ * 2}, {64, 64, 1},
                 CU_TENSOR_MAP_SWIZZLE_128B);
  p.t2 = t2; p.pair = pair; p.gamma = F(Tn + "centerNormScale"); p.beta = F(Tn + "centerNormOffset");
  p.L = L; p.Lp = Lp; p.tiles_j = (Lp + BJ - 1) / BJ; p.num_tiles = (Lp + BI - 1) / BI * p.tiles_j; p.eps = 1e-5f;
  const unsigned grid = (unsigned)std::min(p.num_tiles, smCount());
  auto launch = [&](auto kernel) {
    static std::set<const void*> attrs;
    if (attrs.insert((const void*)kernel).second) smemAttrNamed(kernel, (size_t)O_SMEM, "tri90::triOut90K");
    kernel<<<grid, NTHR, O_SMEM, STREAM>>>(p);
  };
  if (PAIR16) launch(triOut90K<true>); else launch(triOut90K<false>);
}
}  // namespace tri90
