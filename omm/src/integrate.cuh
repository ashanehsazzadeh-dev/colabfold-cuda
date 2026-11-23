// Langevin "middle" integration (OpenMM's LangevinMiddleIntegrator), mixed precision: positions and velocities double,
// forces float. A step:
//   v += dt f/m;  constrain v
//   x' = x + v dt/2;  v = a v + sqrt(kT (1 - a^2)/m) N(0,1);  x' += v dt/2     (a = exp(-gamma dt))
//   constrain x' (against x);  v += (x'_constrained - x'_unconstrained)/dt;  x = x'
// (the thermostatted v is kept: v = (x' - x)/dt would average the velocities either side of the kick and cool the
// system to half its temperature - which is how it showed)
//   remove the centre-of-mass momentum (OpenMM's CMMotionRemover, every step)
// Constraints: clusters (a water; a heavy atom with its hydrogens) of up to 4 atoms and 3 constraints, a thread a cluster.
// Velocities: the constraint equations are linear, so each cluster's (up to 3x3) system is solved exactly, once.
// Positions: SETTLE for a water (analytic, Miyamoto & Kollman 1992, as GROMACS and OpenMM), iterated SHAKE to a relative
// tolerance for the rest. (Iterated RATTLE and SHAKE on every cluster were 41 + 30 us a step on DHFR.)
// Random numbers: Philox-4x32-10 counter-based on (seed, atom, step) - no state, so a captured graph replays correctly.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace omm {

// water: atom[0] is the oxygen, atom[1..2] the hydrogens, dOH and dHH its distances (SETTLE); otherwise SHAKE
struct Cluster { int atom[4]; int na, nc; int ca[3], cb[3]; float d2[3]; int water; double dOH, dHH; };

__device__ __forceinline__ uint4 philox(uint4 ctr, uint2 key) {
#pragma unroll
    for (int r = 0; r < 10; r++) {
        unsigned long long p0 = (unsigned long long)0xD2511F53u * ctr.x, p1 = (unsigned long long)0xCD9E8D57u * ctr.z;
        uint4 n = make_uint4((unsigned)(p1 >> 32) ^ ctr.y ^ key.x, (unsigned)p1, (unsigned)(p0 >> 32) ^ ctr.w ^ key.y, (unsigned)p0);
        ctr = n; key.x += 0x9E3779B9u; key.y += 0xBB67AE85u;
    }
    return ctr;
}
__device__ __forceinline__ double3 gauss3(unsigned seed, int atom, unsigned long long step) {
    uint4 r = philox(make_uint4((unsigned)atom, (unsigned)step, (unsigned)(step >> 32), 0x6f6d6du), make_uint2(seed, 0x5eedu));
    const double s = 2.3283064365386963e-10;    // 2^-32
    double u1 = (r.x + 0.5) * s, u2 = (r.y + 0.5) * s, u3 = (r.z + 0.5) * s, u4 = (r.w + 0.5) * s;
    double m1 = sqrt(-2.0 * log(u1)), m2 = sqrt(-2.0 * log(u3));
    return make_double3(m1 * cospi(2.0 * u2), m1 * sinpi(2.0 * u2), m2 * cospi(2.0 * u4));
}

struct IntegratorConsts { double dt, a, kT, L[3]; unsigned seed; float tol; };
__constant__ IntegratorConsts IC;

__device__ __forceinline__ double wrapd(double d, int k) { return d - IC.L[k] * rint(d / IC.L[k]); }

__global__ void kick(int n, const float4* f, const double* invm, double3* v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    double w = invm[i]; if (w == 0) return;
    float4 g = f[i]; double3 u = v[i];
    u.x += IC.dt * g.x * w; u.y += IC.dt * g.y * w; u.z += IC.dt * g.z * w; v[i] = u;
}
// the velocity constraints exactly: corrections v_a += w_a sum_l g_l s_la r_l (s_la = +1 at p_l, -1 at q_l, r_l = x_p - x_q)
// with r_k . (v'_pk - v'_qk) = 0 for every k - a linear system of at most 3, by Cramer's rule
__global__ void constrainVelocities(int nc, const Cluster* cl, const double3* x, const double* invm, double3* v) {
    int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= nc) return;
    Cluster C = cl[c];
    double3 xr[4], vr[4]; double w[4];
    for (int a = 0; a < C.na; a++) { xr[a] = x[C.atom[a]]; vr[a] = v[C.atom[a]]; w[a] = invm[C.atom[a]]; }
    double3 r[3]; double rhs[3], A[3][3];
    for (int k = 0; k < C.nc; k++) {
        int p = C.ca[k], q = C.cb[k];
        r[k] = make_double3(wrapd(xr[p].x - xr[q].x, 0), wrapd(xr[p].y - xr[q].y, 1), wrapd(xr[p].z - xr[q].z, 2));
        rhs[k] = -(r[k].x * (vr[p].x - vr[q].x) + r[k].y * (vr[p].y - vr[q].y) + r[k].z * (vr[p].z - vr[q].z));
    }
    for (int k = 0; k < C.nc; k++) for (int l = 0; l < C.nc; l++) {
        int pk = C.ca[k], qk = C.cb[k], pl = C.ca[l], ql = C.cb[l];
        double spk = (pk == pl ? 1 : 0) - (pk == ql ? 1 : 0), sqk = (qk == pl ? 1 : 0) - (qk == ql ? 1 : 0);
        double rr = r[k].x * r[l].x + r[k].y * r[l].y + r[k].z * r[l].z;
        A[k][l] = rr * (w[pk] * spk - w[qk] * sqk);
    }
    double g[3] = {0, 0, 0};
    if (C.nc == 1) g[0] = rhs[0] / A[0][0];
    else if (C.nc == 2) { double d = A[0][0] * A[1][1] - A[0][1] * A[1][0];
        g[0] = (rhs[0] * A[1][1] - A[0][1] * rhs[1]) / d; g[1] = (A[0][0] * rhs[1] - rhs[0] * A[1][0]) / d; }
    else {
        double d = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
        for (int k = 0; k < 3; k++) {
            double M[3][3];
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) M[i][j] = j == k ? rhs[i] : A[i][j];
            g[k] = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])) / d;
        }
    }
    for (int l = 0; l < C.nc; l++) {
        int p = C.ca[l], q = C.cb[l];
        vr[p].x += w[p] * g[l] * r[l].x; vr[p].y += w[p] * g[l] * r[l].y; vr[p].z += w[p] * g[l] * r[l].z;
        vr[q].x -= w[q] * g[l] * r[l].x; vr[q].y -= w[q] * g[l] * r[l].y; vr[q].z -= w[q] * g[l] * r[l].z;
    }
    for (int a = 0; a < C.na; a++) v[C.atom[a]] = vr[a];
}
__global__ void drift(int n, const double3* x, const double* invm, double3* v, double3* xp, double3* xu, const unsigned long long* step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    double w = invm[i]; double3 u = v[i], p = x[i];
    if (w == 0) { xp[i] = p; xu[i] = p; return; }
    double h = 0.5 * IC.dt;
    p.x += u.x * h; p.y += u.y * h; p.z += u.z * h;
    double3 g = gauss3(IC.seed, i, *step);
    double b = sqrt(IC.kT * (1 - IC.a * IC.a) * w);
    u.x = IC.a * u.x + b * g.x; u.y = IC.a * u.y + b * g.y; u.z = IC.a * u.z + b * g.z;
    p.x += u.x * h; p.y += u.y * h; p.z += u.z * h;
    v[i] = u; xp[i] = p; xu[i] = p;
}
// SHAKE: move x' along the reference (pre-step) bonds until every |r'|^2 is within tol of d^2
// SETTLE (GROMACS's csettle): old positions a0, b0, c0 obey the constraints; a1, b1, c1 are the new, unconstrained ones
__device__ void settle(const Cluster& C, const double3* x, const double* invm, double3* xp) {
    const double mO = 1 / invm[C.atom[0]], mH = 1 / invm[C.atom[1]], M = mO + 2 * mH;
    const double rc = 0.5 * C.dHH, h = sqrt(C.dOH * C.dOH - rc * rc), ra = 2 * mH * h / M, rb = h - ra;
    double3 A0 = x[C.atom[0]], B0 = x[C.atom[1]], C0 = x[C.atom[2]];
    double3 A1 = xp[C.atom[0]], B1 = xp[C.atom[1]], C1 = xp[C.atom[2]];
    auto sub = [](double3 p, double3 q) { return make_double3(p.x - q.x, p.y - q.y, p.z - q.z); };
    auto crs = [](double3 p, double3 q) { return make_double3(p.y * q.z - p.z * q.y, p.z * q.x - p.x * q.z, p.x * q.y - p.y * q.x); };
    auto dt3 = [](double3 p, double3 q) { return p.x * q.x + p.y * q.y + p.z * q.z; };
    auto nrm = [&](double3 p) { double l = sqrt(dt3(p, p)); return make_double3(p.x / l, p.y / l, p.z / l); };
    double3 b0 = sub(B0, A0), c0 = sub(C0, A0);
    b0 = make_double3(wrapd(b0.x, 0), wrapd(b0.y, 1), wrapd(b0.z, 2)); c0 = make_double3(wrapd(c0.x, 0), wrapd(c0.y, 1), wrapd(c0.z, 2));
    double3 b1 = sub(B1, A1), c1 = sub(C1, A1);
    b1 = make_double3(wrapd(b1.x, 0), wrapd(b1.y, 1), wrapd(b1.z, 2)); c1 = make_double3(wrapd(c1.x, 0), wrapd(c1.y, 1), wrapd(c1.z, 2));
    // new centre of mass, relative to A1; the new positions relative to it
    double3 com = make_double3((mH * (b1.x + c1.x)) / M, (mH * (b1.y + c1.y)) / M, (mH * (b1.z + c1.z)) / M);
    double3 a1 = make_double3(-com.x, -com.y, -com.z), bb1 = sub(b1, com), cc1 = sub(c1, com);
    // frame: z normal to the old plane, x orthogonal to z and a1
    double3 ez = nrm(crs(b0, c0)), ex = nrm(crs(a1, ez)), ey = crs(ez, ex);
    double xb0d = dt3(ex, b0), yb0d = dt3(ey, b0), xc0d = dt3(ex, c0), yc0d = dt3(ey, c0);
    double za1d = dt3(ez, a1), xb1d = dt3(ex, bb1), yb1d = dt3(ey, bb1), zb1d = dt3(ez, bb1), xc1d = dt3(ex, cc1), yc1d = dt3(ey, cc1), zc1d = dt3(ez, cc1);
    double sinphi = za1d / ra, cosphi = sqrt(fmax(0.0, 1 - sinphi * sinphi));
    double sinpsi = (zb1d - zc1d) / (2 * rc * cosphi), cospsi = sqrt(fmax(0.0, 1 - sinpsi * sinpsi));
    double ya2d = ra * cosphi, xb2d = -rc * cospsi, t1 = -rb * cosphi, t2 = rc * sinpsi * sinphi;
    double yb2d = t1 - t2, yc2d = t1 + t2;
    double alpha = xb2d * (xb0d - xc0d) + yb0d * yb2d + yc0d * yc2d;
    double beta = xb2d * (yc0d - yb0d) + xb0d * yb2d + xc0d * yc2d;
    double gamma = xb0d * yb1d - xb1d * yb0d + xc0d * yc1d - xc1d * yc0d;
    double al2be2 = alpha * alpha + beta * beta;
    double sintheta = (alpha * gamma - beta * sqrt(fmax(0.0, al2be2 - gamma * gamma))) / al2be2, costheta = sqrt(fmax(0.0, 1 - sintheta * sintheta));
    double xa3d = -ya2d * sintheta, ya3d = ya2d * costheta, za3d = za1d;
    double xb3d = xb2d * costheta - yb2d * sintheta, yb3d = xb2d * sintheta + yb2d * costheta, zb3d = zb1d;
    double xc3d = -xb2d * costheta - yc2d * sintheta, yc3d = -xb2d * sintheta + yc2d * costheta, zc3d = zc1d;
    auto back = [&](double xd, double yd, double zd) { return make_double3(A1.x + com.x + ex.x * xd + ey.x * yd + ez.x * zd,
                                                                          A1.y + com.y + ex.y * xd + ey.y * yd + ez.y * zd,
                                                                          A1.z + com.z + ex.z * xd + ey.z * yd + ez.z * zd); };
    xp[C.atom[0]] = back(xa3d, ya3d, za3d); xp[C.atom[1]] = back(xb3d, yb3d, zb3d); xp[C.atom[2]] = back(xc3d, yc3d, zc3d);
}
__global__ void constrainPositions(int nc, const Cluster* cl, const double3* x, const double* invm, double3* xp) {
    int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= nc) return;
    Cluster C = cl[c];
    if (C.water) { settle(C, x, invm, xp); return; }
    double3 r0[3], pr[4]; double w[4];
    for (int a = 0; a < C.na; a++) { pr[a] = xp[C.atom[a]]; w[a] = invm[C.atom[a]]; }
    for (int k = 0; k < C.nc; k++) {
        double3 a = x[C.atom[C.ca[k]]], b = x[C.atom[C.cb[k]]];
        r0[k] = make_double3(wrapd(a.x - b.x, 0), wrapd(a.y - b.y, 1), wrapd(a.z - b.z, 2));
    }
    for (int it = 0; it < 200; it++) {
        bool done = true;
        for (int k = 0; k < C.nc; k++) {
            int p = C.ca[k], q = C.cb[k];
            double rx = wrapd(pr[p].x - pr[q].x, 0), ry = wrapd(pr[p].y - pr[q].y, 1), rz = wrapd(pr[p].z - pr[q].z, 2);
            double diff = C.d2[k] - (rx * rx + ry * ry + rz * rz);
            if (fabs(diff) > 2.0 * IC.tol * C.d2[k]) done = false;
            double g = diff / (2.0 * (rx * r0[k].x + ry * r0[k].y + rz * r0[k].z) * (w[p] + w[q]));
            pr[p].x += g * w[p] * r0[k].x; pr[p].y += g * w[p] * r0[k].y; pr[p].z += g * w[p] * r0[k].z;
            pr[q].x -= g * w[q] * r0[k].x; pr[q].y -= g * w[q] * r0[k].y; pr[q].z -= g * w[q] * r0[k].z;
        }
        if (done) break;
    }
    for (int a = 0; a < C.na; a++) xp[C.atom[a]] = pr[a];
}
// v += (x'_c - x'_u)/dt, x = x'_c, the float copy the forces read; and the momentum sum for the centre-of-mass removal
__global__ void finish(int n, double3* x, const double3* xp, const double3* xu, double3* v, const double* mass, const double* q, float4* posq,
                       double* mom, unsigned long long* step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double mx = 0, my = 0, mz = 0;
    if (i < n) {
        double3 b = xp[i], c = xu[i], u = v[i];
        u.x += (b.x - c.x) / IC.dt; u.y += (b.y - c.y) / IC.dt; u.z += (b.z - c.z) / IC.dt;
        x[i] = b; v[i] = u;
        posq[i] = make_float4((float)b.x, (float)b.y, (float)b.z, (float)q[i]);
        mx = mass[i] * u.x; my = mass[i] * u.y; mz = mass[i] * u.z;
    }
    for (int o = 16; o; o >>= 1) { mx += __shfl_xor_sync(0xffffffffu, mx, o); my += __shfl_xor_sync(0xffffffffu, my, o); mz += __shfl_xor_sync(0xffffffffu, mz, o); }
    if ((threadIdx.x & 31) == 0) { atomicAdd(&mom[0], mx); atomicAdd(&mom[1], my); atomicAdd(&mom[2], mz); }
    if (i == 0) *step += 1;
}
__global__ void removeMomentum(int n, double3* v, double* mom, double invTotalMass) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    double3 u = v[i];
    u.x -= mom[0] * invTotalMass; u.y -= mom[1] * invTotalMass; u.z -= mom[2] * invTotalMass; v[i] = u;
}
__global__ void zeroMomentum(double* mom) { if (threadIdx.x < 3) mom[threadIdx.x] = 0; }
__global__ void kinetic(int n, const double3* v, const double* mass, double* ke) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double e = 0;
    if (i < n) { double3 u = v[i]; e = 0.5 * mass[i] * (u.x * u.x + u.y * u.y + u.z * u.z); }
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(ke, e);
}

// the largest relative constraint violation, |r^2 - d^2| / d^2, into *err (float bits, atomicMax on non-negatives)
__global__ void constraintError(int nc, const Cluster* cl, const double3* x, unsigned* err) {
    int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= nc) return;
    Cluster C = cl[c]; float worst = 0;
    for (int k = 0; k < C.nc; k++) {
        double3 a = x[C.atom[C.ca[k]]], b = x[C.atom[C.cb[k]]];
        double rx = wrapd(a.x - b.x, 0), ry = wrapd(a.y - b.y, 1), rz = wrapd(a.z - b.z, 2);
        worst = fmaxf(worst, (float)(fabs(rx * rx + ry * ry + rz * rz - C.d2[k]) / C.d2[k]));
    }
    atomicMax(err, __float_as_uint(worst));
}

}  // namespace omm
