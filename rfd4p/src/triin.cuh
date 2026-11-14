// The triangle's input side in one kernel (Ampere on, --fast): the fused a/b projection with its gates, the gating
// and the mask in registers, a and b written channel-major, and linear_g's raw output beside them - af3's
// triInGemmK (af3/src/triingemm.cuh: a 128 x 128 tile a block of four warps, both operands through a three-stage
// cp.async pipeline) at THIS model's widths. af3's kernel assumes the hidden width is the pair width; here the pair
// is 384 and the triangle's hidden 256, so the a/b tiles number H / 32 where af3's number C / 32 - which is the only
// thing that differs, and why this is a copy of that kernel's epilogue around its own main loop (tgMain), not a
// change to a file three other ports compile.
//
// It replaces two cuBLAS GEMMs (384 -> 1024 and 384 -> 384) and `gatePlanes`, a pass that read four plane sets and
// wrote two: the gated a and b are the only thing that reaches memory.
#pragma once
#include "../../af3/src/triingemm.cuh"

namespace rfd4p {
// X: the LN'd rows [pairs][C] f16; a, b: [H][cs] planes (cs the plane stride); t2: [pairs][C], linear_g's raw output
template <int C, int H>
__global__ void __launch_bounds__(128) triInK(const half* __restrict__ X, const float* __restrict__ mask,
    const half* __restrict__ Wg, half* __restrict__ a, half* __restrict__ b, half* __restrict__ t2, size_t pp, size_t cs) {
  constexpr int NAB = H / 32, NT = NAB + C / 128, LDT = 72;
  extern __shared__ __align__(16) unsigned char smem[];
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  int wm = warp & 1, wn = warp >> 1;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  const half* Wt = Wg + (size_t)t * C * 128;
  float msk[4][2];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      size_t q = row0 + wm * 64 + mi * 16 + g + h * 8;
      float v = 0.f;
      if (t < NAB && q < pp) v = mask ? mask[q] : 1.f;
      msk[mi][h] = v;
    }
  }
  float acc[4][8][4] = {};
  tgMain<C>(X, Wt, row0, pp, smem, acc);
  __syncthreads();
  if (t < NAB) {
    half* Ta = (half*)smem + warp * 2 * 16 * LDT;
    half* Tb = Ta + 16 * LDT;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g;
      const float m0 = msk[mi][0], m1 = msk[mi][1];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int chl = j * 4 + tig;
        const float* p = acc[mi][j]; const float* q = acc[mi][j + 4];
        Ta[chl * LDT + r0] = __float2half(p[0] * sigmH(q[0]) * m0);
        Tb[chl * LDT + r0] = __float2half(p[1] * sigmH(q[1]) * m0);
        Ta[chl * LDT + r0 + 8] = __float2half(p[2] * sigmH(q[2]) * m1);
        Tb[chl * LDT + r0 + 8] = __float2half(p[3] * sigmH(q[3]) * m1);
      }
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int idx = lane + 32 * i, chl = idx >> 3, r8 = (idx & 7) * 8;
      size_t q = row0 + wm * 64 + r8;
      if (q < cs) {
        size_t at = (size_t)(t * 32 + wn * 16 + chl) * cs + q;
        *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + chl * LDT + r8);
        *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + chl * LDT + r8);
      }
    }
  } else {
    int c0 = (t - NAB) * 128 + wn * 64 + 2 * tig;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      size_t q0 = row0 + wm * 64 + mi * 16 + g, q1 = q0 + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (q0 < pp) *reinterpret_cast<half2*>(t2 + q0 * C + c0 + j * 8) = __floats2half2_rn(acc[mi][j][0], acc[mi][j][1]);
        if (q1 < pp) *reinterpret_cast<half2*>(t2 + q1 * C + c0 + j * 8) = __floats2half2_rn(acc[mi][j][2], acc[mi][j][3]);
      }
    }
  }
}

// The weights as tgMain's [tile][k][128] tiles: H / 32 tiles of [a/b projection 32 | their gates 32 | 32 | 32] - a
// projection column 2ch being a's channel ch and 2ch + 1 b's, so a warp's 64 columns hold 32 products and their
// gates - then C / 128 tiles of linear_g. Made once a triangle.
inline const half* triInWeights(const std::string& pre, int C, int H) {
  static std::map<std::string, const half*> cache;
  auto it = cache.find(pre);
  if (it != cache.end()) return it->second;
  auto host = [&](const std::string& name, size_t want) {
    const std::string k = "w/" + pre + name;      // (trunk.cuh's wn())
    if (lenW(k) != want) { fprintf(stderr, "%s has %zu elements, not %zu\n", k.c_str(), lenW(k), want); exit(1); }
    std::vector<float> v(want);
    CK(cudaMemcpy(v.data(), W(k), want * sizeof(float), cudaMemcpyDeviceToHost));
    return v;
  };
  const std::vector<float> ap = host(".linear_a_p.weight", (size_t)H * C), ag = host(".linear_a_g.weight", (size_t)H * C),
                           bp = host(".linear_b_p.weight", (size_t)H * C), bg = host(".linear_b_g.weight", (size_t)H * C),
                           gl = host(".linear_g.weight", (size_t)C * C);
  const int NAB = H / 32, NT = NAB + C / 128;
  std::vector<half> q((size_t)NT * C * 128);
  for (int t = 0; t < NT; ++t)
    for (int k = 0; k < C; ++k)
      for (int cl = 0; cl < 128; ++cl) {
        float v;
        if (t < NAB) {
          const int seg = cl >> 5, p = t * 64 + (seg >> 1) * 32 + (cl & 31), ch = p >> 1;
          const std::vector<float>& w = (p & 1) ? ((seg & 1) ? bg : bp) : ((seg & 1) ? ag : ap);
          v = w[(size_t)ch * C + k];
        } else {
          v = gl[(size_t)((t - NAB) * 128 + cl) * C + k];
        }
        q[((size_t)t * C + k) * 128 + cl] = __float2half(v);
      }
  half* d;
  CK(cudaMalloc(&d, q.size() * sizeof(half)));
  CK(cudaMemcpy(d, q.data(), q.size() * sizeof(half), cudaMemcpyHostToDevice));
  return cache.emplace(pre, d).first->second;
}

// True if it ran: a, b at planes[0], planes[2 H cs] (linearPlanes' places for the gated a and b), t2 [pairs][C].
inline bool triIn(const half* X, const float* mask, const std::string& pre, half* a, half* b, half* t2, size_t pairs,
                  size_t cs, int C, int H) {
  constexpr size_t smem = triInGemmSmem();
  if (ccOf() < 80 || C != 384 || H != 256 || !fitsSmem(smem)) return false;
  const half* Wg = triInWeights(pre, C, H);
  const size_t rowTiles = (pairs + 127) / 128;
  constexpr int NT = 256 / 32 + 384 / 128;
  const dim3 grid = rowTiles <= 65535 ? dim3(NT, (unsigned)rowTiles) : dim3((unsigned)(rowTiles * NT), 1);
  static bool attr = false;
  if (!attr) { smemAttr((triInK<384, 256>), (int)smem); attr = true; }
  triInK<384, 256><<<grid, 128, smem, STREAM>>>(X, mask, Wg, a, b, t2, pairs, cs);
  return true;
}
}  // namespace rfd4p
