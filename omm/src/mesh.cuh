// ESP's long-range half on the GPU: spread the charges onto an n^3 mesh with a prolate window, FFT, multiply by the
// influence function, inverse FFT, and interpolate each atom's force with the window's derivative (omm/ref/esp.py).
//
// The window is phi(x) = prod_k psi_0^{c1}(2 x_k / (P h)), P points a dimension: atom at x touches the P mesh points
// m with |x - m h| < P h / 2, the first m = floor(x/h - P/2) + 1. psi is a polynomial in u (Horner, as Pg is).
// The influence function G(k) = k_coul 4 pi / k^2 chihat(k rc) h^6 / (What(k)^2 L^3) (k = 0: zero) folds the window's
// deconvolution and every normalisation in; cuFFT's transforms are unnormalised, so
//   E = 1/2 sum_k G |B_k|^2,   c = C2R(G B),   F_i = -q_i sum_m grad phi(x_i - m h) c_m.
#pragma once
#include <cuda_runtime.h>
#include <cufft.h>

namespace omm {

constexpr int NWIN = 9;           // the window's polynomial terms (degree 8 in u: the fp32 floor - 9.2e-6 against numpy on DHFR, 8.1e-6 at degree 11)

struct MeshConsts {
    int n, P;                     // mesh points a dimension; window points a dimension
    float h, inv_h, two_over_Ph;  // spacing; 2/(P h)
    float L, invL;
    float win[NWIN], dwin[NWIN];  // psi_0^{c1}(s) and dpsi/du as polynomials in u = s^2
};
__constant__ MeshConsts MC;

// window weights and their derivatives along one axis for coordinate x (wrapped into [0, L)): first mesh index m0
template <int P>
__device__ __forceinline__ void windowAxis(float x, int& m0, float* w, float* dw) {
    float xs = x * MC.inv_h;
    m0 = (int)floorf(xs - 0.5f * P) + 1;
#pragma unroll
    for (int a = 0; a < P; a++) {
        float s = (xs - (float)(m0 + a)) * MC.h * MC.two_over_Ph;        // in (-1, 1)
        float u = s * s;
        float p = horner<NWIN>(MC.win, u), dp = horner<NWIN - 1>(MC.dwin, u);
        bool in = u < 1.f;
        w[a] = in ? p : 0.f;
        dw[a] = in ? 2.f * s * dp * MC.two_over_Ph : 0.f;                  // d psi(s(x))/dx
    }
}
// m within a mesh's width of the box (a window start, a drifted atom's): two compares, no division
__device__ __forceinline__ int wrapIndex(int m) { int n = MC.n; m += m < 0 ? n : 0; m -= m >= n ? n : 0; return m; }




// Spreading as a small dense product: a block a (column, z slab). The slab is sum_a (q wx)(x) wy(y) wz(z): stage each
// atom once with its z weights expanded over the slab (ZS values, zero outside its window), then a thread a (line, quarter
// of the atoms) accumulates ZS outputs with no branch but a range test in x and y, the quarters meet in shared memory, and
// each slab point is added into the mesh once.
constexpr int ZS = 8, SPMAX = 256, NSUB = 4, WMAX = 12;   // slab depth (the code assumes 8), atoms a block, atom quarters, sub-mesh side
template <int P>
__global__ void __launch_bounds__(256) spreadDense(const int* colPadStart, const int* colPadEnd,
                                                   const float4* spos, const int* slotAtom, float* grid, int* overflow) {
    __shared__ int sx0[SPMAX], sy0[SPMAX]; __shared__ float swx[SPMAX][P], swy[SPMAX][P];
    __shared__ __align__(16) float szr[SPMAX][ZS];
    __shared__ float tile[NSUB][WMAX * WMAX * ZS]; __shared__ int cnt, lo[2], hi[2];   // a copy a quarter: plain stores
    const int nz = (MC.n + ZS - 1) / ZS, col = blockIdx.x / nz, z0 = (blockIdx.x % nz) * ZS, n = MC.n;
    if (threadIdx.x == 0) { cnt = 0; lo[0] = lo[1] = 0x7fffffff; hi[0] = hi[1] = -0x7fffffff; }
    __syncthreads();
    for (int s = colPadStart[col] + threadIdx.x; s < colPadEnd[col]; s += blockDim.x) {
        if (slotAtom[s] < 0) continue;
        float4 p = spos[s]; if (p.w == 0.f) continue;
        int mz; float wz[P], d[P];
        windowAxis<P>(p.z, mz, wz, d);
        int off = z0 - mz; off += off < 0 ? n : 0; off -= off >= n ? n : 0;
        if (off >= P && off + ZS <= n) continue;
        int k = atomicAdd(&cnt, 1); if (k >= SPMAX) { atomicMax(overflow, k + 1); continue; }
        int mx, my; float wx[P], wy[P];
        windowAxis<P>(p.x, mx, wx, d); windowAxis<P>(p.y, my, wy, d);
        sx0[k] = mx; sy0[k] = my;
        atomicMin(&lo[0], mx); atomicMax(&hi[0], mx); atomicMin(&lo[1], my); atomicMax(&hi[1], my);
#pragma unroll
        for (int a = 0; a < P; a++) { swx[k][a] = p.w * wx[a]; swy[k][a] = wy[a]; }
#pragma unroll
        for (int t = 0; t < ZS; t++) {
            int c = z0 + t - mz; c += c < 0 ? n : 0; c -= c >= n ? n : 0;   // window index of slab point t
            szr[k][t] = (c < P && z0 + t < n) ? wz[c] : 0.f;
        }
    }
    __syncthreads();
    // the slab's x and y extent from the atoms' own window starts (atoms drift from their column between re-sorts)
    const int na = min(cnt, SPMAX);
    if (na == 0) return;
    const int bx = lo[0], by = lo[1], Wx = hi[0] - lo[0] + P, Wy = hi[1] - lo[1] + P;
    if (Wx > WMAX || Wy > WMAX) { if (threadIdx.x == 0) atomicMax(overflow, 300000 + max(Wx, Wy)); return; }
    for (int k = threadIdx.x; k < na; k += blockDim.x) { sx0[k] -= bx; sy0[k] -= by; }
    __syncthreads();
    const int W = Wy, lines = Wx * Wy;
    for (int i = threadIdx.x; i < lines * NSUB; i += blockDim.x) {
        const int line = i % lines, sub = i / lines, lx = line / W, ly = line % W;
        float v[ZS];
#pragma unroll
        for (int t = 0; t < ZS; t++) v[t] = 0.f;
        for (int k = sub; k < na; k += NSUB) {
            int ax = lx - sx0[k], ay = ly - sy0[k];
            bool in = (unsigned)ax < (unsigned)P && (unsigned)ay < (unsigned)P;
            float wxy = in ? swx[k][in ? ax : 0] * swy[k][in ? ay : 0] : 0.f;
            const float4 z1 = *reinterpret_cast<const float4*>(&szr[k][0]), z2 = *reinterpret_cast<const float4*>(&szr[k][4]);
            v[0] += wxy * z1.x; v[1] += wxy * z1.y; v[2] += wxy * z1.z; v[3] += wxy * z1.w;
            v[4] += wxy * z2.x; v[5] += wxy * z2.y; v[6] += wxy * z2.z; v[7] += wxy * z2.w;
        }
        float4* out = reinterpret_cast<float4*>(&tile[sub][line * ZS]);
        out[0] = make_float4(v[0], v[1], v[2], v[3]); out[1] = make_float4(v[4], v[5], v[6], v[7]);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < lines * ZS; i += blockDim.x) {
        float v = tile[0][i] + tile[1][i] + tile[2][i] + tile[3][i]; const int lz = i & (ZS - 1), line = i >> 3;   // ZS = 8
        if (v == 0.f || z0 + lz >= n) continue;
        const int lx = line / W, ly = line - lx * W;
        atomicAdd(grid + ((size_t)wrapIndex(bx + lx) * n + wrapIndex(by + ly)) * n + z0 + lz, v);
    }
}

// the half spectrum (n x n x (n/2+1)): multiply by G; with energy, also sum 1/2 G |B|^2 (interior kz counted twice)
template <bool ENERGY>
__global__ void applyInfluence(int total, const float* G, cufftComplex* B, double* energy) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float e = 0;
    if (i < total) {
        float g = G[i]; cufftComplex b = B[i];
        if (ENERGY) {
            int nh = MC.n / 2 + 1, kz = i % nh;
            float mult = (kz == 0 || (MC.n % 2 == 0 && kz == MC.n / 2)) ? 1.f : 2.f;
            e = 0.5f * mult * g * (b.x * b.x + b.y * b.y);
        }
        b.x *= g; b.y *= g; B[i] = b;
    }
    if (ENERGY) {
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if ((threadIdx.x & 31) == 0) atomicAdd(energy, (double)e);
    }
}

// a thread an atom: F = -q sum grad(phi) c, added into force (sorted slots)
template <int P>
__global__ void interpolateForces(int nslots, const float4* spos, const int* slotAtom, const float* cgrid, float4* force) {
    int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= nslots) return;
    if (slotAtom[s] < 0) return;
    float4 p = spos[s]; if (p.w == 0.f) return;
    int mx, my, mz; float wx[P], wy[P], wz[P], dx[P], dy[P], dz[P];
    windowAxis<P>(p.x, mx, wx, dx); windowAxis<P>(p.y, my, wy, dy); windowAxis<P>(p.z, mz, wz, dz);
    const int n = MC.n;
    float fx = 0, fy = 0, fz = 0;
#pragma unroll
    for (int a = 0; a < P; a++) {
        int ix = wrapIndex(mx + a);
#pragma unroll
        for (int b = 0; b < P; b++) {
            int iy = wrapIndex(my + b);
            const float* row = cgrid + ((size_t)ix * n + iy) * n;
            float sx = 0, sz = 0;
#pragma unroll
            for (int c = 0; c < P; c++) { float v = __ldg(row + wrapIndex(mz + c)); sx += wz[c] * v; sz += dz[c] * v; }
            fx += dx[a] * wy[b] * sx; fy += wx[a] * dy[b] * sx; fz += wx[a] * wy[b] * sz;
        }
    }
    float q = p.w;
    atomicAdd(&force[s].x, -q * fx); atomicAdd(&force[s].y, -q * fy); atomicAdd(&force[s].z, -q * fz);
}

}  // namespace omm
