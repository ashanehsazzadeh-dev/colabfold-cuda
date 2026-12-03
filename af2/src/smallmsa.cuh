// A few rows against wide weights: a short single sequence's MSA track.
//
// AF2 without an alignment runs its MSA modules on one row of the MSA - a hundred rows of 256 channels through weights
// of up to a megabyte. cuBLASLt's GEMMs take those calls at 6-9 us each, their tiles sized for real MSAs. Here a block
// owns ONE 16-column tile of the weight and 32 rows, so the weight is read once across the grid and each block's work
// is a single stage:
//
//   smallGemm<K, TI, SM_LIN | SM_RELU>   out (f16) = act(rows @ W + b), the rows LayerNorm'd here when lnS is given
//   smallGemm<K, TI, SM_ADD>             x (bf16, in place) += rows @ W + b
//   smallGemm<K, TI, SM_GATE>            out (f16, N / 2 wide) = (rows @ Wv + bv) * sigmoid(rows @ Wg + bg): W's tiles
//                                        eight value columns then their eight gates (tiledVg), b the values' then the gates'
//
// K is the rows' width, 256 or 1,024 (a block holds a 256-wide quarter's A fragments in registers and reloads them a
// quarter at a time); W comes tiled, [N / 16][K][16] (tileColumns). At 72 rows: the q/k/v/gate projection's GEMM
// 6.4 -> 5 us, the column attention's value-and-gate GEMM 6 -> 4.3, the transition's two 14.9 -> 14.0 (5.6 + 8.4).
// The idea is colabfold-kernels' small.py, where it pays far more: there the calls it replaced were XLA's, a GEMM and
// two or three elementwise kernels each. f16 rows are staged by asynchronous copies; bf16 ones are converted a
// thread's load at a time, which is slow (8.6 against 5.6 us), so the callers hand it f16.
#pragma once

namespace sm {
constexpr int NC = 16, C = 256;
enum { SM_LIN = 0, SM_RELU = 1, SM_ADD = 2, SM_GATE = 3 };
template <int K, int WARPS> __host__ __device__ constexpr size_t smemOf() {
  return (size_t)16 * WARPS * (K + 8) * 2 + 2 * (size_t)C * NC * 2;
}

template <int K, class TI, int MODE, int WARPS>
__global__ void __launch_bounds__(32 * WARPS) smallGemmK(const TI* __restrict__ x, size_t rows,
    const float* __restrict__ lnS, const float* __restrict__ lnO, const half* __restrict__ Wt,
    const float* __restrict__ bias, int N, int tpb, void* __restrict__ outv) {
  constexpr int R = 16 * WARPS, KQ = K / C, LDX = K + 8, KS = C / 16, NTH = 32 * WARPS;
  constexpr size_t XS = (size_t)R * LDX * 2, STAGE = (size_t)C * NC * 2;
  static_assert(K % C == 0 && (C * (NC / 8)) % NTH == 0, "whole quarters, whole chunks a thread");
  extern __shared__ __align__(16) unsigned char smem[];
  half* Xs = (half*)smem;
  auto Ws = [&](int st) { return (half*)(smem + XS + st * STAGE); };
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R;
  const int tiles = N / NC, n0 = (int)blockIdx.y * tpb, n1 = n0 + tpb < tiles ? n0 + tpb : tiles;
  const int steps = (n1 - n0) * KQ;
  constexpr int ITER = C * (NC / 8) / NTH;
  // step s: column tile n0 + s / KQ, the weight's rows of quarter s % KQ
  auto issue = [&](int s, int st) {
    half* w = Ws(st);
    const half* src = Wt + ((size_t)(n0 + s / KQ) * K + (size_t)(s % KQ) * C) * NC;
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      const int t = it * NTH + (int)threadIdx.x, k = t / (NC / 8), c = (t % (NC / 8)) * 8;
      cpAsync16(w + stageSw<NC>(k, c), src + (size_t)k * NC + c, true);
    }
    cpCommit();
  };
  issue(0, 0);
  // the block's rows as f16 in shared memory: LayerNorm'd, or as they are
  if (lnS) {
    if constexpr (K == C) {
      lnRowsToShared<C, R, WARPS, TI>(reinterpret_cast<const float*>(x),
                                      [&](int r) { size_t row = row0 + r; return row < rows ? row : SIZE_MAX; },
                                      lnS, lnO, Xs, LDX, warp, lane);
    }
  } else if constexpr (std::is_same_v<TI, half>) {
    // (f16 rows: asynchronous copies, all in flight at once - loaded and stored one after another, 1,024-wide rows
    // were 64 round trips a thread)
    for (int t = (int)threadIdx.x; t < R * (K / 8); t += NTH) {
      const int r = t / (K / 8), c = (t % (K / 8)) * 8;
      const size_t row = row0 + r;
      cpAsync16(Xs + r * LDX + c, x + (row < rows ? row : 0) * K + c, row < rows);
    }
    cpCommit();
  } else {
    for (int t = (int)threadIdx.x; t < R * (K / 8); t += NTH) {
      const int r = t / (K / 8), c = (t % (K / 8)) * 8;
      const size_t row = row0 + r;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (row < rows) {
        v = *reinterpret_cast<const uint4*>(x + row * K + c);
        __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&v);
        half2* h = reinterpret_cast<half2*>(&v);
#pragma unroll
        for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(b[e]); h[e] = __floats2half2_rn(f.x, f.y); }
      }
      *reinterpret_cast<uint4*>(Xs + r * LDX + c) = v;
    }
  }
  cpWait<0>();
  __syncthreads();
  if (steps > 1) issue(1, 1);
  uint32_t xa[KS][4];
  float acc[2][4];
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  for (int s = 0; s < steps; ++s) {
    const int st = s & 1, n = n0 + s / KQ, kq = s % KQ;
    if (s > 0) {
      cpWait<0>();
      __syncthreads();
      if (s + 1 < steps) issue(s + 1, st ^ 1);
    }
    if (kq == 0) {
#pragma unroll
      for (int i = 0; i < 2; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
    }
    if (KQ > 1 || s == 0) {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], Xs + (warp * 16 + (lane & 15)) * LDX + kq * C + ks * 16 + (lane >> 4) * 8);
    }
    const half* w = Ws(st);
    uint32_t f[2][4];
    ldsm4t(f[0], w + stageSw<NC>(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) { ldsm4t(f[cur ^ 1], w + stageSw<NC>((ks + 1) * 16 + kl, cl)); }
      mma16816(acc[0], xa[ks], f[cur][0], f[cur][1]);
      mma16816(acc[1], xa[ks], f[cur][2], f[cur][3]);
    }
    if (kq != KQ - 1) { continue; }
    if constexpr (MODE == SM_GATE) {
      // acc[0]: the tile's eight values, acc[1]: their gates - a thread has both of a channel
      const size_t ra = row0 + warp * 16 + g, rb = ra + 8;
      const int c = n * (NC / 2) + tig * 2;
      const float2 bv = __ldg(reinterpret_cast<const float2*>(bias + c)), bg = __ldg(reinterpret_cast<const float2*>(bias + N / 2 + c));
      half* out = reinterpret_cast<half*>(outv) + c;
      if (ra < rows) { *reinterpret_cast<half2*>(out + ra * (size_t)(N / 2)) = __floats2half2_rn((acc[0][0] + bv.x) * sigm(acc[1][0] + bg.x), (acc[0][1] + bv.y) * sigm(acc[1][1] + bg.y)); }
      if (rb < rows) { *reinterpret_cast<half2*>(out + rb * (size_t)(N / 2)) = __floats2half2_rn((acc[0][2] + bv.x) * sigm(acc[1][2] + bg.x), (acc[0][3] + bv.y) * sigm(acc[1][3] + bg.y)); }
      continue;
    }
    // the tile's 16 columns of this warp's 16 rows: a thread holds rows g and g + 8 at columns nt * 8 + tig * 2, + 1
    const size_t ra = row0 + warp * 16 + g, rb = ra + 8;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int col = n * NC + nt * 8 + tig * 2;
      const float2 b = bias ? __ldg(reinterpret_cast<const float2*>(bias + col)) : make_float2(0.f, 0.f);
      float v0 = acc[nt][0] + b.x, v1 = acc[nt][1] + b.y, v2 = acc[nt][2] + b.x, v3 = acc[nt][3] + b.y;
      if constexpr (MODE == SM_ADD) {
        __nv_bfloat162* out = reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(outv) + col);
        if (ra < rows) {
          const float2 r = __bfloat1622float2(out[ra * (size_t)(N / 2)]);
          out[ra * (size_t)(N / 2)] = __floats2bfloat162_rn(r.x + v0, r.y + v1);
        }
        if (rb < rows) {
          const float2 r = __bfloat1622float2(out[rb * (size_t)(N / 2)]);
          out[rb * (size_t)(N / 2)] = __floats2bfloat162_rn(r.x + v2, r.y + v3);
        }
      } else {
        if constexpr (MODE == SM_RELU) { v0 = fmaxf(v0, 0.f); v1 = fmaxf(v1, 0.f); v2 = fmaxf(v2, 0.f); v3 = fmaxf(v3, 0.f); }
        half2* out = reinterpret_cast<half2*>(reinterpret_cast<half*>(outv) + col);
        if (ra < rows) { out[ra * (size_t)(N / 2)] = __floats2half2_rn(v0, v1); }
        if (rb < rows) { out[rb * (size_t)(N / 2)] = __floats2half2_rn(v2, v3); }
      }
    }
  }
}

// rows up to which these take a call: a single sequence of up to 128 residues. Past that cuBLASLt's GEMMs are level
// (136, 168 and 264 rows) or ahead (528): each row block here reads the whole weight
constexpr size_t MAX_ROWS = 128;
inline constexpr const char* SM_TR_LN = "ftr.xnh";      // (the transition's LayerNorm'd rows, f16, emitted for it)
inline bool on(size_t rows) { return FAST && ccOf() >= 80 && rows <= MAX_ROWS; }

// W [K][N] (f16) as the kernel streams it, [N / 16][K][16]: made once a weight, forgotten with the weights
inline const half* tiled(const std::string& key, const half* W, int K, int N) {
  static LF_TLS std::map<std::string, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { cache.clear(); }); hooked = true; }
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  half* out = wpool<half>((size_t)K * N);
  tileColumns(W, K, N, 0, N, NC, out);
  return cache[key] = out;
}

// [Wv | Wg] ([K][2 Wp], f16) as SM_GATE streams it: [Wp / 8][K][8 value columns, their 8 gates]
__global__ void tileVgK(const half* __restrict__ W, int K, int Wp, half* __restrict__ out) {
  const size_t e = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (e >= (size_t)K * 2 * Wp) return;
  const int c = (int)(e % NC); const size_t rest = e / NC; const int k = (int)(rest % K), t = (int)(rest / K);
  *reinterpret_cast<uint4*>(out + e) = *reinterpret_cast<const uint4*>(W + (size_t)k * 2 * Wp + (c ? Wp : 0) + t * (NC / 2));
}
inline const half* tiledVg(const std::string& key, const half* W, int K, int Wp) {
  static LF_TLS std::map<std::string, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { cache.clear(); }); hooked = true; }
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  half* out = wpool<half>((size_t)K * 2 * Wp);
  tileVgK<<<(unsigned)(((size_t)K * 2 * Wp / 8 + 255) / 256), 256, 0, STREAM>>>(W, K, Wp, out);
  return cache[key] = out;
}

// out [rows][N] (f16; SM_ADD: bf16, added into; SM_GATE: N / 2 wide) from x [rows][K]; lnS null: x's rows as they are
template <int K, class TI, int MODE>
inline void smallGemm(const TI* x, size_t rows, const float* lnS, const float* lnO, const half* Wt, const float* bias,
                      int N, void* out) {
  constexpr int WARPS = 2, R = 16 * WARPS;
  constexpr size_t smem = smemOf<K, WARPS>();
  if (N % NC != 0 || (lnS && K != C)) { fprintf(stderr, "af2 smallGemm: %d columns of a %d-wide input\n", N, K); lfExit(1); }
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((smallGemmK<K, TI, MODE, WARPS>), (int)smem); attr = true; }
  // (one column tile a block: two or four a block, or 64 rows a block, were level or behind at 72..528 rows)
  const dim3 grid((unsigned)((rows + R - 1) / R), (unsigned)(N / NC));
  smallGemmK<K, TI, MODE, WARPS><<<grid, 32 * WARPS, smem, STREAM>>>(x, rows, lnS, lnO, Wt, bias, N, 1, out);
}
}  // namespace sm
