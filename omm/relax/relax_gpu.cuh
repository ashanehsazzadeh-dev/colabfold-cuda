// omm's relax on the GPU: a System's energy and forces (relax.h's, as energyHost computes them) for the minimizer.
// Nonbonded: every pair, no cutoff (amber99sb in vacuum, as AlphaFold's relax runs it), a thread an atom over 128-atom
// tiles of the others, the pair's difference in double and its arithmetic in float, accumulated in double; a pair
// the exceptions replace is skipped by a mask over the 128 atoms after the lower one (the exceptions of a protein's
// atoms in residue order lie within ~35 of each other; one further - a disulfide's - is taken out exactly in double).
// The exceptions, bonded terms, restraints and the minimizer's constraint springs: a thread a term, in double.
#pragma once
#include "relax.h"
#include <cuda_runtime.h>

namespace omm_relax {

#define RCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) fail(std::string("CUDA: ") + cudaGetErrorString(e_) + " at " #x); } while (0)

constexpr int EXW = 128;
constexpr int RXJ = 1024;   // the others a block takes (rxNonbonded's grid is atoms / 128 x atoms / RXJ)   // the exclusion mask's window: bit d - 1 for the pair (i, i + d), d = 1..128

__global__ void rxNonbonded(int n, const double* x, const float* q, const float* sig, const float* eps, const ulonglong2* exm, double* f, double* energy) {
    __shared__ double sx[128][3]; __shared__ float sq[128], ss[128], se[128];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double xi[3] = {0, 0, 0}; float qi = 0, si = 0, ei = 0; ulonglong2 mi = make_ulonglong2(0, 0);
    if (i < n) { for (int m = 0; m < 3; m++) xi[m] = x[3 * i + m]; qi = q[i]; si = sig[i]; ei = eps[i]; mi = exm[i]; }
    double fx = 0, fy = 0, fz = 0, e = 0;
    // (blockIdx.y: a chunk of RXJ of the others - a few thousand atoms fill the GPU only so)
    const int jEnd = min(n, (int)(blockIdx.y + 1) * RXJ);
    for (int j0 = blockIdx.y * RXJ; j0 < jEnd; j0 += 128) {
        const int jl = j0 + threadIdx.x;
        __syncthreads();
        if (jl < jEnd) { for (int m = 0; m < 3; m++) sx[threadIdx.x][m] = x[3 * jl + m]; sq[threadIdx.x] = q[jl]; ss[threadIdx.x] = sig[jl]; se[threadIdx.x] = eps[jl]; }
        __syncthreads();
        if (i >= n) continue;
        const int jn = min(128, jEnd - j0);
        for (int t = 0; t < jn; t++) {
            const int j = j0 + t; if (j == i) continue;
            const int d = j - i;
            if (d > 0 && d <= EXW) { const unsigned long long w = d <= 64 ? mi.x : mi.y; if ((w >> ((d - 1) & 63)) & 1ull) continue; }
            if (d < 0 && d >= -EXW) { const ulonglong2 mj = exm[j]; const int dd = -d; const unsigned long long w = dd <= 64 ? mj.x : mj.y; if ((w >> ((dd - 1) & 63)) & 1ull) continue; }
            const float dx = (float)(xi[0] - sx[t][0]), dy = (float)(xi[1] - sx[t][1]), dz = (float)(xi[2] - sx[t][2]);
            const float r2 = dx * dx + dy * dy + dz * dz, ir2 = 1.f / r2, ir = sqrtf(ir2);
            const float sg = 0.5f * (si + ss[t]), ep = sqrtf(ei * se[t]);
            const float s2 = sg * sg * ir2, s6 = s2 * s2 * s2;
            const float qq = 138.935456f * qi * sq[t] * ir;
            e += 0.5 * (double)(qq + 4.f * ep * (s6 * s6 - s6));
            const float g = (qq + 24.f * ep * (2.f * s6 * s6 - s6)) * ir2;
            fx += g * dx; fy += g * dy; fz += g * dz;
        }
    }
    if (i < n) { atomicAdd(&f[3 * i], fx); atomicAdd(&f[3 * i + 1], fy); atomicAdd(&f[3 * i + 2], fz); }
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(energy, e);
}

// a pair in double: sign +1 adds it, -1 takes it out (an excluded pair the mask did not cover)
__device__ __forceinline__ void rxPair(const double* x, int i, int j, double qq, double sg, double ep, double sign, double* f, double& e) {
    double d[3]; for (int m = 0; m < 3; m++) d[m] = x[3 * i + m] - x[3 * j + m];
    const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2], ir2 = 1 / r2, ir = sqrt(ir2), s6 = pow(sg * sg * ir2, 3);
    e += sign * (138.935456 * qq * ir + 4 * ep * (s6 * s6 - s6));
    const double g = sign * (138.935456 * qq * ir + 24 * ep * (2 * s6 * s6 - s6)) * ir2;
    for (int m = 0; m < 3; m++) { atomicAdd(&f[3 * i + m], g * d[m]); atomicAdd(&f[3 * j + m], -g * d[m]); }
}

struct DPair { int i, j; double qq, sig, eps, sign; };
__global__ void rxPairs(int np, const DPair* p, const double* x, double* f, double* energy) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x; double e = 0;
    if (k < np) rxPair(x, p[k].i, p[k].j, p[k].qq, p[k].sig, p[k].eps, p[k].sign, f, e);
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if ((threadIdx.x & 31) == 0 && e != 0) atomicAdd(energy, e);
}
__global__ void rxBonds(int nb, const Bond* b, const double* x, double* f, double* energy) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x; double e = 0;
    if (k < nb) {
        const Bond B = b[k]; double d[3]; for (int m = 0; m < 3; m++) d[m] = x[3 * B.i + m] - x[3 * B.j + m];
        const double r = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), dr = r - B.r0; e = 0.5 * B.k * dr * dr;
        const double g = B.k * dr / r; for (int m = 0; m < 3; m++) { atomicAdd(&f[3 * B.i + m], -g * d[m]); atomicAdd(&f[3 * B.j + m], g * d[m]); }
    }
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if ((threadIdx.x & 31) == 0 && e != 0) atomicAdd(energy, e);
}
__global__ void rxAngles(int na, const Angle* a, const double* x, double* f, double* energy) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x; double e = 0;
    if (k < na) {
        const Angle A = a[k]; double u[3], v[3]; for (int m = 0; m < 3; m++) { u[m] = x[3 * A.i + m] - x[3 * A.j + m]; v[m] = x[3 * A.l + m] - x[3 * A.j + m]; }
        const double ru = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]), rv = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        double c = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (ru * rv); c = fmax(-1.0, fmin(1.0, c));
        const double dth = acos(c) - A.th0, s = fmax(1e-12, sqrt(1 - c * c)), g = -A.k * dth / s; e = 0.5 * A.k * dth * dth;
        for (int m = 0; m < 3; m++) {
            const double dci = (v[m] / (ru * rv) - c * u[m] / (ru * ru)), dcl = (u[m] / (ru * rv) - c * v[m] / (rv * rv));
            atomicAdd(&f[3 * A.i + m], -g * dci); atomicAdd(&f[3 * A.l + m], -g * dcl); atomicAdd(&f[3 * A.j + m], g * (dci + dcl));
        }
    }
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if ((threadIdx.x & 31) == 0 && e != 0) atomicAdd(energy, e);
}
__global__ void rxTorsions(int nt, const Torsion* t, const double* x, double* f, double* energy) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x; double e = 0;
    if (k < nt) {
        const Torsion T = t[k];
        double rij[3], rkj[3], rkl[3]; for (int q = 0; q < 3; q++) { rij[q] = x[3 * T.i + q] - x[3 * T.j + q]; rkj[q] = x[3 * T.l + q] - x[3 * T.j + q]; rkl[q] = x[3 * T.l + q] - x[3 * T.m + q]; }
        const double mv[3] = {rij[1] * rkj[2] - rij[2] * rkj[1], rij[2] * rkj[0] - rij[0] * rkj[2], rij[0] * rkj[1] - rij[1] * rkj[0]};
        const double nv[3] = {rkj[1] * rkl[2] - rkj[2] * rkl[1], rkj[2] * rkl[0] - rkj[0] * rkl[2], rkj[0] * rkl[1] - rkj[1] * rkl[0]};
        const double m2 = mv[0] * mv[0] + mv[1] * mv[1] + mv[2] * mv[2], n2 = nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2];
        const double rkjn = sqrt(rkj[0] * rkj[0] + rkj[1] * rkj[1] + rkj[2] * rkj[2]);
        double c = (mv[0] * nv[0] + mv[1] * nv[1] + mv[2] * nv[2]) / sqrt(m2 * n2); c = fmax(-1.0, fmin(1.0, c));
        const double phi = ((rij[0] * nv[0] + rij[1] * nv[1] + rij[2] * nv[2]) < 0 ? -1.0 : 1.0) * acos(c);
        e = T.k * (1 + cos(T.per * phi - T.phase)); const double dV = -T.k * T.per * sin(T.per * phi - T.phase);
        const double p_ = (rij[0] * rkj[0] + rij[1] * rkj[1] + rij[2] * rkj[2]) / (rkjn * rkjn), q_ = (rkl[0] * rkj[0] + rkl[1] * rkj[1] + rkl[2] * rkj[2]) / (rkjn * rkjn);
        for (int q = 0; q < 3; q++) {
            const double fi = -dV * rkjn / m2 * mv[q], fl = dV * rkjn / n2 * nv[q];
            atomicAdd(&f[3 * T.i + q], fi); atomicAdd(&f[3 * T.m + q], fl);
            atomicAdd(&f[3 * T.j + q], -fi + p_ * fi - q_ * fl); atomicAdd(&f[3 * T.l + q], -fl - p_ * fi + q_ * fl);
        }
    }
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if ((threadIdx.x & 31) == 0 && e != 0) atomicAdd(energy, e);
}
// harmonic springs to fixed points (the restraints: 0.5 k |x - x0|^2) and between atoms (the minimizer's constraints:
// 0.5 k (r - d)^2), each k given per term so one kernel serves both
struct DSpring { int i, j; double d, k; double x0[3]; };   // j < 0: to the point x0
__global__ void rxSprings(int ns, const DSpring* s, const double* x, double* f, double* energy) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x; double e = 0;
    if (k < ns) {
        const DSpring S = s[k];
        if (S.j < 0) { double d[3]; for (int m = 0; m < 3; m++) d[m] = x[3 * S.i + m] - S.x0[m]; e = 0.5 * S.k * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]); for (int m = 0; m < 3; m++) atomicAdd(&f[3 * S.i + m], -S.k * d[m]); }
        else {
            double d[3]; for (int m = 0; m < 3; m++) d[m] = x[3 * S.j + m] - x[3 * S.i + m];
            const double r = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), dr = r - S.d; e = 0.5 * S.k * dr * dr;
            for (int m = 0; m < 3; m++) { atomicAdd(&f[3 * S.i + m], S.k * dr * d[m] / r); atomicAdd(&f[3 * S.j + m], -S.k * dr * d[m] / r); }
        }
    }
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if ((threadIdx.x & 31) == 0 && e != 0) atomicAdd(energy, e);
}

// A System on the device: energy and forces at any positions, the restraints (k to x0 on the restrained atoms) and
// the constraint springs (k, set per call) included
struct GpuSystem {
    int n = 0; double *x = nullptr, *f = nullptr, *energy = nullptr; float *q = nullptr, *sig = nullptr, *eps = nullptr; ulonglong2* exm = nullptr;
    Bond* bonds = nullptr; Angle* angles = nullptr; Torsion* tors = nullptr; DPair* pairs = nullptr; DSpring* springs = nullptr; DSpring* cons = nullptr;
    int nb = 0, na = 0, nt = 0, np = 0, ns = 0, nc = 0; cudaStream_t st = nullptr;
    std::vector<DSpring> hcons;
    GpuSystem() = default; GpuSystem(const GpuSystem&) = delete; GpuSystem& operator=(const GpuSystem&) = delete;
    ~GpuSystem() {   // (a resident server relaxes job after job: nothing kept)
        for (void* p : {(void*)x, (void*)f, (void*)energy, (void*)q, (void*)sig, (void*)eps, (void*)exm, (void*)bonds, (void*)angles, (void*)tors, (void*)pairs, (void*)springs, (void*)cons}) if (p) cudaFree(p);
        if (st) cudaStreamDestroy(st);
    }
    template <typename T> static void up(T*& d, const std::vector<T>& v) { if (v.empty()) return; RCK(cudaMalloc(&d, v.size() * sizeof(T))); RCK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    void setup(const System& S, const std::vector<char>& restrain, const std::vector<double>& x0, double kRestraint) {
        n = S.n; RCK(cudaStreamCreate(&st));
        std::vector<float> hq(n), hs(n), he(n); for (int i = 0; i < n; i++) { hq[i] = S.q[i]; hs[i] = S.sig[i]; he[i] = S.eps[i]; }
        std::vector<ulonglong2> hm(n, make_ulonglong2(0, 0)); std::vector<DPair> hp;
        for (const Exception& e : S.exceptions) {
            const int lo = std::min(e.i, e.j), d = std::abs(e.i - e.j);
            if (d <= EXW) { if (d <= 64) hm[lo].x |= 1ull << (d - 1); else hm[lo].y |= 1ull << (d - 65); }
            else hp.push_back({e.i, e.j, S.q[e.i] * S.q[e.j], 0.5 * (S.sig[e.i] + S.sig[e.j]), std::sqrt(S.eps[e.i] * S.eps[e.j]), -1.0});   // (out of the all-pairs sum)
            if (e.qq != 0 || e.eps != 0) hp.push_back({e.i, e.j, e.qq, e.sig, e.eps, 1.0});
        }
        std::vector<DSpring> hsp; for (int i = 0; i < n; i++) if (restrain[i]) { DSpring s{i, -1, 0, kRestraint, {x0[3 * i], x0[3 * i + 1], x0[3 * i + 2]}}; hsp.push_back(s); }
        for (const Constraint& c : S.cons) hcons.push_back({c.i, c.j, c.d, 0, {0, 0, 0}});
        up(q, hq); up(sig, hs); up(eps, he); up(exm, hm); up(bonds, S.bonds); up(angles, S.angles); up(tors, S.torsions); up(pairs, hp); up(springs, hsp); up(cons, hcons);
        nb = S.bonds.size(); na = S.angles.size(); nt = S.torsions.size(); np = hp.size(); ns = hsp.size(); nc = hcons.size();
        RCK(cudaMalloc(&x, 3 * n * 8)); RCK(cudaMalloc(&f, 3 * n * 8)); RCK(cudaMalloc(&energy, 8));
    }
    void setConstraintK(double k) { for (auto& c : hcons) c.k = k; if (nc) RCK(cudaMemcpy(cons, hcons.data(), nc * sizeof(DSpring), cudaMemcpyHostToDevice)); }
    // energy at x (host, 3n, nm); forces into force (host, 3n, kJ/mol/nm)
    double evaluate(const double* hx, double* force) {
        RCK(cudaMemcpyAsync(x, hx, 3 * n * 8, cudaMemcpyHostToDevice, st)); RCK(cudaMemsetAsync(f, 0, 3 * n * 8, st)); RCK(cudaMemsetAsync(energy, 0, 8, st));
        auto G = [](int m) { return (m + 127) / 128; };
        rxNonbonded<<<dim3(G(n), (n + RXJ - 1) / RXJ), 128, 0, st>>>(n, x, q, sig, eps, exm, f, energy);
        if (np) rxPairs<<<G(np), 128, 0, st>>>(np, pairs, x, f, energy);
        if (nb) rxBonds<<<G(nb), 128, 0, st>>>(nb, bonds, x, f, energy);
        if (na) rxAngles<<<G(na), 128, 0, st>>>(na, angles, x, f, energy);
        if (nt) rxTorsions<<<G(nt), 128, 0, st>>>(nt, tors, x, f, energy);
        if (ns) rxSprings<<<G(ns), 128, 0, st>>>(ns, springs, x, f, energy);
        if (nc && hcons[0].k != 0) rxSprings<<<G(nc), 128, 0, st>>>(nc, cons, x, f, energy);
        double e; RCK(cudaMemcpyAsync(force, f, 3 * n * 8, cudaMemcpyDeviceToHost, st)); RCK(cudaMemcpyAsync(&e, energy, 8, cudaMemcpyDeviceToHost, st)); RCK(cudaStreamSynchronize(st));
        RCK(cudaGetLastError());
        return e;
    }
};

}  // namespace omm_relax
