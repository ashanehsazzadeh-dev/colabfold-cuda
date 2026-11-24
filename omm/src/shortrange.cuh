// The constants every short-range kernel reads, and the exception kernel. The pair list and pair kernel are pairlist.cuh.
//
// Coulomb, short range: qq (1 - g(s))/r = qq (1/r - Pg(u)/rc), s = r/rc, u = s^2, g(s) = s Pg(u);
// force/r = qq (1/r^3 + 2 Pg'(u)/rc^3). Pg is a polynomial in u (omm/src/prolate.h) evaluated by Horner in fp32.
#pragma once
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdint>

namespace omm {

constexpr int NPG = 8;            // Pg's terms (degree 7 in u): a compile-time count, so Horner unrolls. Degree 7 is the fp32 floor
                                  // (force rel RMS 8e-6 on DHFR against 5e-6 at degree 9; 6e-5 at degree 6)

struct PairConsts {
    float rc, rc2, inv_rc, two_inv_rc3, k_coul;   // k_coul = 138.935456 (OpenMM's 1/(4 pi eps0))
    float L[3], invL[3];
    float pg[NPG], dpg[NPG];                      // Pg and dPg/du, lowest first
    float inv_rc2, dpgs[NPG];                     // 1/rc^2; dPg/du times 2/rc^3 (the pair kernel's force term, folded)
    int lcap;                                     // a group's list room (entries; the list's stride): setSkins
    float colw[2];                                // the columns' widths along x and y (they follow the box: setBox; read at run time
                                                  // so a captured graph survives a box change)
    int swOn; float rsw, invSw;                   // OpenMM's LJ switching function: on, from rsw to rc (invSw = 1 / (rc - rsw))
};
__constant__ PairConsts PC;

template <int N> __device__ __forceinline__ float horner(const float* c, float u) {
    float s = c[N - 1];
#pragma unroll
    for (int j = N - 2; j >= 0; j--) s = fmaf(s, u, c[j]);
    return s;
}
// OpenMM's switching function on a pair's LJ (NonbondedForce.setUseSwitchingFunction): past rsw its energy times
// S = 1 - 10 x^3 + 15 x^4 - 6 x^5, x = (r - rsw) / (rc - rsw); the force over r then fr S - E S' / r. ir = 1 / r
__device__ __forceinline__ void ljSwitch(float r2, float ir, float& elj, float& frlj) {
    if (!PC.swOn) return;
    const float r = r2 * ir; if (r <= PC.rsw) return;
    const float x = (r - PC.rsw) * PC.invSw, S = 1.f + x * x * x * (-10.f + x * (15.f - 6.f * x)), dS = x * x * (-30.f + x * (60.f - 30.f * x)) * PC.invSw;
    frlj = frlj * S - elj * dS * ir; elj *= S;
}
__device__ __forceinline__ float wrap(float d, int k) { return d - PC.L[k] * rintf(d * PC.invL[k]); }

// each exception: its own Coulomb (full 1/r) and LJ, minus the mesh's long-range share qi qj g(s)/r = qi qj Pg(u)/rc.
// Indices are the ORIGINAL atom numbers; forces land in sorted order through inv.
__global__ void exceptionForces(int nexc, const int* ei, const int* ej, const float4* eprm, const int* inv,
                                const float4* spos, float4* force, double* energy) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    float en = 0;
    if (e < nexc) {
        int a = inv[ei[e]], b = inv[ej[e]];
        float4 pa = spos[a], pb = spos[b], pr = eprm[e];       // pr: chargeProd, sigma, epsilon
        float dx = wrap(pa.x - pb.x, 0), dy = wrap(pa.y - pb.y, 1), dz = wrap(pa.z - pb.z, 2);
        float r2 = dx * dx + dy * dy + dz * dz, ir = rsqrtf(r2), ir2 = ir * ir;
        float qm = PC.k_coul * pa.w * pb.w, qe = PC.k_coul * pr.x;
        float fr = qe * ir * ir2, ee = qe * ir;
        if (r2 < PC.rc2) {
            float u = r2 * PC.inv_rc * PC.inv_rc;
            float pg = horner<NPG>(PC.pg, u), dpg = horner<NPG - 1>(PC.dpg, u);
            ee -= qm * pg * PC.inv_rc; fr += qm * dpg * PC.two_inv_rc3;   // -d/dr(-qm Pg/rc) = +qm 2r Pg'/rc^3
        } else {                                               // past the cutoff g = 1: the mesh holds all of qm/r
            ee -= qm * ir; fr -= qm * ir * ir2;
        }
        if (pr.z != 0.f) {
            float sr2 = pr.y * pr.y * ir2, sr6 = sr2 * sr2 * sr2;
            ee += 4.f * pr.z * (sr6 * sr6 - sr6); fr += 24.f * pr.z * (2.f * sr6 * sr6 - sr6) * ir2;
        }
        en = ee;
        atomicAdd(&force[a].x, fr * dx); atomicAdd(&force[a].y, fr * dy); atomicAdd(&force[a].z, fr * dz);
        atomicAdd(&force[b].x, -fr * dx); atomicAdd(&force[b].y, -fr * dy); atomicAdd(&force[b].z, -fr * dz);
    }
    if (energy) {
        for (int o = 16; o; o >>= 1) en += __shfl_xor_sync(0xffffffffu, en, o);
        if ((threadIdx.x & 31) == 0) atomicAdd(energy, (double)en);
    }
}

}  // namespace omm
