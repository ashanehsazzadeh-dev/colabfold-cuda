// The bonded forces in OpenMM's forms: HarmonicBondForce E = k/2 (r - r0)^2, HarmonicAngleForce E = k/2 (theta - theta0)^2,
// PeriodicTorsionForce E = k (1 + cos(n phi - phase)). A thread a term, system order, minimum image on every vector,
// forces added atomically. Held to OpenMM's own bonded forces (omm-md --check).
#pragma once
#include "shortrange.cuh"   // PC (the box), wrap

namespace omm {

struct BondTerm { int i, j; float r0, k; };
struct AngleTerm { int i, j, k; float t0, kk; };
struct TorsionTerm { int i, j, k, l, n; float phase, kk; };

__device__ __forceinline__ float3 dvec(const float4* x, int a, int b) {     // x_a - x_b, minimum image
    float4 p = x[a], q = x[b];
    return make_float3(wrap(p.x - q.x, 0), wrap(p.y - q.y, 1), wrap(p.z - q.z, 2));
}
__device__ __forceinline__ void addf(float4* f, int a, float x, float y, float z) {
    atomicAdd(&f[a].x, x); atomicAdd(&f[a].y, y); atomicAdd(&f[a].z, z);
}
__device__ __forceinline__ float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float3 cross3(float3 a, float3 b) { return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }

template <bool ENERGY>
__global__ void bondedForces(int nb, const BondTerm* bonds, int na, const AngleTerm* angles, int nt, const TorsionTerm* tors,
                             const float4* x, float4* f, double* energy) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    float e = 0.f;
    if (t < nb) {
        BondTerm b = bonds[t];
        float3 d = dvec(x, b.i, b.j); float r = sqrtf(dot3(d, d)), dr = r - b.r0;
        if (ENERGY) e = 0.5f * b.k * dr * dr;
        float s = -b.k * dr / r;
        addf(f, b.i, s * d.x, s * d.y, s * d.z); addf(f, b.j, -s * d.x, -s * d.y, -s * d.z);
    } else if (t < nb + na) {
        AngleTerm a = angles[t - nb];
        float3 v1 = dvec(x, a.i, a.j), v2 = dvec(x, a.k, a.j);
        float l1 = sqrtf(dot3(v1, v1)), l2 = sqrtf(dot3(v2, v2));
        float c = fminf(1.f, fmaxf(-1.f, dot3(v1, v2) / (l1 * l2)));
        float th = acosf(c), s = sqrtf(fmaxf(1e-12f, 1.f - c * c)), dE = a.kk * (th - a.t0);
        if (ENERGY) e = 0.5f * a.kk * (th - a.t0) * (th - a.t0);
        // F_i = dE/(l1 sin) (v2/l2 - c v1/l1), F_k = dE/(l2 sin) (v1/l1 - c v2/l2), F_j = -(F_i + F_k)
        float gi = dE / (l1 * s), gk = dE / (l2 * s);
        float3 fi = make_float3(gi * (v2.x / l2 - c * v1.x / l1), gi * (v2.y / l2 - c * v1.y / l1), gi * (v2.z / l2 - c * v1.z / l1));
        float3 fk = make_float3(gk * (v1.x / l1 - c * v2.x / l2), gk * (v1.y / l1 - c * v2.y / l2), gk * (v1.z / l1 - c * v2.z / l2));
        addf(f, a.i, fi.x, fi.y, fi.z); addf(f, a.k, fk.x, fk.y, fk.z); addf(f, a.j, -fi.x - fk.x, -fi.y - fk.y, -fi.z - fk.z);
    } else if (t < nb + na + nt) {
        TorsionTerm q = tors[t - nb - na];
        // GROMACS's form (do_dih_fup): r_ij = x_i - x_j, r_kj = x_k - x_j, r_kl = x_k - x_l, m = r_ij x r_kj, n = r_kj x r_kl
        float3 rij = dvec(x, q.i, q.j), rkj = dvec(x, q.k, q.j), rkl = dvec(x, q.k, q.l);
        float3 m = cross3(rij, rkj), nn = cross3(rkj, rkl);
        float lkj2 = dot3(rkj, rkj), lkj = sqrtf(lkj2);
        float phi = atan2f(lkj * dot3(rij, nn), dot3(m, nn));
        float arg = q.n * phi - q.phase;
        if (ENERGY) e = q.kk * (1.f + cosf(arg));
        float dE = -q.kk * q.n * sinf(arg);                     // dE/dphi
        float im = dE * lkj / dot3(m, m), in_ = dE * lkj / dot3(nn, nn);
        float3 fi = make_float3(-im * m.x, -im * m.y, -im * m.z), fl = make_float3(in_ * nn.x, in_ * nn.y, in_ * nn.z);
        float p = dot3(rij, rkj) / lkj2, r = dot3(rkl, rkj) / lkj2;
        float3 sv = make_float3(p * fi.x - r * fl.x, p * fi.y - r * fl.y, p * fi.z - r * fl.z);
        float3 fj = make_float3(-(fi.x - sv.x), -(fi.y - sv.y), -(fi.z - sv.z));
        float3 fk = make_float3(-(fl.x + sv.x), -(fl.y + sv.y), -(fl.z + sv.z));
        addf(f, q.i, fi.x, fi.y, fi.z); addf(f, q.j, fj.x, fj.y, fj.z); addf(f, q.k, fk.x, fk.y, fk.z); addf(f, q.l, fl.x, fl.y, fl.z);
    }
    if (ENERGY) {
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if ((threadIdx.x & 31) == 0) atomicAdd(energy, (double)e);
    }
}

}  // namespace omm
