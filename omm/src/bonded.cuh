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

// The bonded terms and the exceptions without atomics, in two passes. termForces: a thread a term (bonds, then angles,
// torsions, exceptions - contiguous ranges, so a warp rarely mixes kinds) writes the force on each of its atoms into a
// slot of its own. sumSlots: a thread an atom adds its slots and stores the atom's force. (A thread a term adding into its atoms was ~1.8M float atomics a
// step on ApoA1: bonded 57 us and exceptions 41. A thread an atom computing every term it is in was 180 us on DHFR:
// a few protein atoms carry ~100 terms and their warps ran long after the rest.) Exceptions here are the nonbonded
// force's: their own Coulomb and LJ at full range, minus the mesh's share qi qj g(s)/r (PC holds the split).
struct ExceptionTerm { int i, j; float qq, sig, eps; };
struct TermBases { int nb, na, nt, nx; };   // counts of each kind

template <bool ENERGY>
// tslot: each term's slots, one an atom of it (int4; bonds and exceptions use .x .y, angles .x .y .z) - numbered in the
// per-atom order, so an atom's slots are contiguous and sumSlots streams them (numbered by term, the sum gathered from
// all over memory: 76 us on ApoA1)
__global__ void termForces(TermBases T, const BondTerm* bonds, const AngleTerm* angles, const TorsionTerm* tors,
                           const ExceptionTerm* exc, const int4* tslot, const float4* x, float4* slot, double* energy) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    float e = 0.f;
    if (t < T.nb) {
        BondTerm b = bonds[t];
        float3 d = dvec(x, b.i, b.j); float r = sqrtf(dot3(d, d)), dr = r - b.r0;
        if (ENERGY) e = 0.5f * b.k * dr * dr;
        float s = -b.k * dr / r;
        int4 o = tslot[t];
        slot[o.x] = make_float4(s * d.x, s * d.y, s * d.z, 0.f); slot[o.y] = make_float4(-s * d.x, -s * d.y, -s * d.z, 0.f);
    } else if ((t -= T.nb) < T.na) {
        AngleTerm a = angles[t];
        float3 v1 = dvec(x, a.i, a.j), v2 = dvec(x, a.k, a.j);
        float l1 = sqrtf(dot3(v1, v1)), l2 = sqrtf(dot3(v2, v2));
        float c = fminf(1.f, fmaxf(-1.f, dot3(v1, v2) / (l1 * l2)));
        float th = acosf(c), sn = sqrtf(fmaxf(1e-12f, 1.f - c * c)), dE = a.kk * (th - a.t0);
        if (ENERGY) e = 0.5f * a.kk * (th - a.t0) * (th - a.t0);
        float gi = dE / (l1 * sn), gk = dE / (l2 * sn);
        float3 fi = make_float3(gi * (v2.x / l2 - c * v1.x / l1), gi * (v2.y / l2 - c * v1.y / l1), gi * (v2.z / l2 - c * v1.z / l1));
        float3 fk = make_float3(gk * (v1.x / l1 - c * v2.x / l2), gk * (v1.y / l1 - c * v2.y / l2), gk * (v1.z / l1 - c * v2.z / l2));
        int4 o = tslot[T.nb + t];
        slot[o.x] = make_float4(fi.x, fi.y, fi.z, 0.f); slot[o.y] = make_float4(-fi.x - fk.x, -fi.y - fk.y, -fi.z - fk.z, 0.f); slot[o.z] = make_float4(fk.x, fk.y, fk.z, 0.f);
    } else if ((t -= T.na) < T.nt) {
        TorsionTerm q = tors[t];
        float3 rij = dvec(x, q.i, q.j), rkj = dvec(x, q.k, q.j), rkl = dvec(x, q.k, q.l);
        float3 m = cross3(rij, rkj), nn = cross3(rkj, rkl);
        float lkj2 = dot3(rkj, rkj), lkj = sqrtf(lkj2);
        float phi = atan2f(lkj * dot3(rij, nn), dot3(m, nn));
        float arg = q.n * phi - q.phase;
        if (ENERGY) e = q.kk * (1.f + cosf(arg));
        float dE = -q.kk * q.n * sinf(arg);
        float im = dE * lkj / dot3(m, m), in_ = dE * lkj / dot3(nn, nn);
        float3 fi = make_float3(-im * m.x, -im * m.y, -im * m.z), fl = make_float3(in_ * nn.x, in_ * nn.y, in_ * nn.z);
        float p = dot3(rij, rkj) / lkj2, rr = dot3(rkl, rkj) / lkj2;
        float3 sv = make_float3(p * fi.x - rr * fl.x, p * fi.y - rr * fl.y, p * fi.z - rr * fl.z);
        int4 o = tslot[T.nb + T.na + t];
        slot[o.x] = make_float4(fi.x, fi.y, fi.z, 0.f);
        slot[o.y] = make_float4(-(fi.x - sv.x), -(fi.y - sv.y), -(fi.z - sv.z), 0.f);
        slot[o.z] = make_float4(-(fl.x + sv.x), -(fl.y + sv.y), -(fl.z + sv.z), 0.f);
        slot[o.w] = make_float4(fl.x, fl.y, fl.z, 0.f);
    } else if ((t -= T.nt) < T.nx) {
        ExceptionTerm q = exc[t];
        float3 d = dvec(x, q.i, q.j);
        float r2 = dot3(d, d), ir = rsqrtf(r2), ir2 = ir * ir;
        float qm = PC.k_coul * x[q.i].w * x[q.j].w, qe = PC.k_coul * q.qq;
        float fr = qe * ir * ir2, ee = qe * ir;
        if (r2 < PC.rc2) {
            float u = r2 * PC.inv_rc * PC.inv_rc;
            float pg = horner<NPG>(PC.pg, u), dpg = horner<NPG - 1>(PC.dpg, u);
            ee -= qm * pg * PC.inv_rc; fr += qm * dpg * PC.two_inv_rc3;
        } else { ee -= qm * ir; fr -= qm * ir * ir2; }
        if (q.eps != 0.f) {
            float sr2 = q.sig * q.sig * ir2, sr6 = sr2 * sr2 * sr2;
            ee += 4.f * q.eps * (sr6 * sr6 - sr6); fr += 24.f * q.eps * (2.f * sr6 * sr6 - sr6) * ir2;
        }
        if (ENERGY) e = ee;
        int4 o = tslot[T.nb + T.na + T.nt + t];
        slot[o.x] = make_float4(fr * d.x, fr * d.y, fr * d.z, 0.f); slot[o.y] = make_float4(-fr * d.x, -fr * d.y, -fr * d.z, 0.f);
    }
    if (ENERGY) {
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if ((threadIdx.x & 31) == 0) atomicAdd(energy, (double)e);
    }
}
// a warp 32 consecutive atoms: their slots (contiguous) read in passes of 32 by the warp - coalesced - and summed by a
// segmented shuffle reduction keyed on each slot's atom; the last lane of each run adds into the atom's shared sum
// (runs in one pass are distinct atoms: no conflict). A thread an atom walking its own slots was 45 us on ApoA1.
__global__ void sumSlotsWarp(int n, const int* start, const int* owner, const float4* slot, float4* f) {
    __shared__ float acc[4][32][3];
    const int wl = threadIdx.x >> 5, l = threadIdx.x & 31, a0 = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 32;
    acc[wl][l][0] = acc[wl][l][1] = acc[wl][l][2] = 0.f;
    __syncwarp();
    if (a0 >= n) return;
    const int s0 = start[a0], s1 = start[min(n, a0 + 32)];
    for (int b = s0; b < s1; b += 32) {
        int k = b + l; bool in = k < s1;
        float4 g = in ? slot[k] : make_float4(0.f, 0.f, 0.f, 0.f);
        int o = in ? owner[k] : -1;
        float x = g.x, y = g.y, z = g.z;
        // inclusive segmented scan towards higher lanes: lane l adds lane l-d if both belong to one atom
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float xs = __shfl_up_sync(0xffffffffu, x, d), ys = __shfl_up_sync(0xffffffffu, y, d), zs = __shfl_up_sync(0xffffffffu, z, d);
            int os = __shfl_up_sync(0xffffffffu, o, d);
            if (l >= d && os == o) { x += xs; y += ys; z += zs; }
        }
        int on = __shfl_down_sync(0xffffffffu, o, 1);
        if (in && (l == 31 || on != o)) { int t = o - a0; acc[wl][t][0] += x; acc[wl][t][1] += y; acc[wl][t][2] += z; }
        __syncwarp();
    }
    if (a0 + l < n) f[a0 + l] = make_float4(acc[wl][l][0], acc[wl][l][1], acc[wl][l][2], 0.f);
}
// balanced: a warp a fixed chunk of SCH slots (whatever atoms they belong to), every load issued before the sums; the
// last lane of each atom's run in a pass adds it into f atomically (f zeroed beforehand) - about an atomic triple an atom,
// not a term. (32 atoms a warp left warps with protein atoms looping long after the rest: 42 us on ApoA1.)
constexpr int SCH = 256;
__global__ void sumSlotsChunk(int nslots, const int* owner, const float4* slot, float4* f) {
    const int l = threadIdx.x & 31, b0 = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * SCH;
    if (b0 >= nslots) return;
    float4 g[SCH / 32]; int o[SCH / 32];
#pragma unroll
    for (int it = 0; it < SCH / 32; it++) {
        int k = b0 + it * 32 + l; bool in = k < nslots;
        g[it] = in ? __ldg(slot + k) : make_float4(0.f, 0.f, 0.f, 0.f); o[it] = in ? __ldg(owner + k) : -1 - l;
    }
#pragma unroll
    for (int it = 0; it < SCH / 32; it++) {
        float x = g[it].x, y = g[it].y, z = g[it].z; const int ow = o[it];
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float xs = __shfl_up_sync(0xffffffffu, x, d), ys = __shfl_up_sync(0xffffffffu, y, d), zs = __shfl_up_sync(0xffffffffu, z, d);
            int os = __shfl_up_sync(0xffffffffu, ow, d);
            if (l >= d && os == ow) { x += xs; y += ys; z += zs; }
        }
        int on = __shfl_down_sync(0xffffffffu, ow, 1);
        if (ow >= 0 && (l == 31 || on != ow)) { atomicAdd(&f[ow].x, x); atomicAdd(&f[ow].y, y); atomicAdd(&f[ow].z, z); }
    }
}
__global__ void sumSlots(int n, const int* start, const float4* slot, float4* f) {
    int a = blockIdx.x * blockDim.x + threadIdx.x; if (a >= n) return;
    float x = 0.f, y = 0.f, z = 0.f;
    for (int k = start[a]; k < start[a + 1]; k++) { float4 g = slot[k]; x += g.x; y += g.y; z += g.z; }
    f[a] = make_float4(x, y, z, 0.f);
}

}  // namespace omm
