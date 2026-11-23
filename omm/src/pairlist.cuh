// The pair list and pair kernel: 8-atom groups against atom lists (full lists, no Newton's third law).
//
// Layout. Atoms are binned into xy COLUMNS (col nm wide, 0.45 measured best), sorted by z inside a column, and each column is padded to a
// multiple of 8 slots, so a GROUP (8 consecutive slots) never straddles two columns and is compact: ~0.35 nm across.
// Padding slots hold no atom (valid = 0) and are never listed.
//
// Lists. A group lists every real atom within cutoff + skin of any of its atoms (half: of later groups, or later in its
// own), with an INTERACT byte per entry: bit k says the group's k-th atom is within reach of this one and is not an
// exception with it (nor itself). sortLists then orders each group's entries by that byte, so a warp's 32 lanes mostly
// share a pattern and skip the same atoms together (the pair kernel's branch on the byte is then nearly uniform).
// Measured on DHFR (numpy, omm/ref): 35% of the evaluated slots are real pairs, against 6-9% for 32x32 cluster
// tiles in any ordering.
//
// Entries. entry = slot << 5 | code: code = (sx+1)*9 + (sy+1)*3 + (sz+1) names the periodic image of j that is near the
// group (j + s*L), found once at build, so the kernel subtracts instead of wrapping every pair (3 adds for 3 muls, 3
// roundings and 3 FMAs on the pipe the kernel is bound by).
//
// Kernel (groupForcesT). A HALF list - each pair once: a group lists only atoms of later groups, and its own later atoms.
// One warp a group; lane l takes entries l, l+32, ... and walks the group's atoms from shared memory (a broadcast), so
// j's force stays in the lane and is added once an entry; the group's forces sum across the warp once at the end.
#pragma once
#include "shortrange.cuh"     // PairConsts, PC, horner, wrap
#ifndef OMM_GS
#define OMM_GS 8
#endif

namespace omm {

constexpr int GS = OMM_GS;         // atoms a group (the exclusion byte holds up to 8)
constexpr int LCAP = 1536;        // list entries a group (a fold past it fails loudly)

// column key: column id in the high bits, z quantised in the low 32
__global__ void columnKeys(int n, const float4* pos, int ncol, float colw, unsigned long long* key, int* idx, int* colCount) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    float4 p = pos[i];
    float x = p.x - PC.L[0] * floorf(p.x * PC.invL[0]), y = p.y - PC.L[1] * floorf(p.y * PC.invL[1]), z = p.z - PC.L[2] * floorf(p.z * PC.invL[2]);
    int cx = min(ncol - 1, (int)(x / colw)), cy = min(ncol - 1, (int)(y / colw));
    int col = cx * ncol + cy;
    unsigned zq = (unsigned)fminf(4294967040.f, z * PC.invL[2] * 4294967040.f);
    key[i] = ((unsigned long long)col << 32) | zq; idx[i] = i;
    atomicAdd(&colCount[col], 1);
}
__global__ void padColumns(int ncols, const int* count, int* padded) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < ncols) padded[i] = (count[i] + GS - 1) & ~(GS - 1);
}
__global__ void columnEnds(int ncols, const int* start, const int* padded, int* end) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < ncols) end[i] = start[i] + padded[i];
}
// slot of each sorted atom: its column's padded start + its rank in the column
__global__ void placeSlots(int n, const unsigned long long* skey, const int* order, const int* colStart, const int* colPadStart,
                           const float4* pos, const float2* lj, float4* spos, float2* slj, int* inv, int* slotAtom) {
    int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= n) return;
    int col = (int)(skey[s] >> 32), slot = colPadStart[col] + (s - colStart[col]);
    int i = order[s]; float4 p = pos[i];
    p.x -= PC.L[0] * floorf(p.x * PC.invL[0]); p.y -= PC.L[1] * floorf(p.y * PC.invL[1]); p.z -= PC.L[2] * floorf(p.z * PC.invL[2]);
    spos[slot] = p; slj[slot] = lj[i]; inv[i] = slot; slotAtom[slot] = i;
}
// group boxes over the real atoms (centre, half extent); a group straddling the box edge is unwrapped against its first
__global__ void groupBoxes(int ngroups, const float4* spos, const int* slotAtom, float4* bc, float4* bh) {
    int g = blockIdx.x * blockDim.x + threadIdx.x; if (g >= ngroups) return;
    float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f}, x0[3]; bool first = true;
    for (int a = 0; a < GS; a++) {
        int s = g * GS + a; if (slotAtom[s] < 0) continue;
        float4 p = spos[s]; float x[3] = {p.x, p.y, p.z};
        if (first) { x0[0] = x[0]; x0[1] = x[1]; x0[2] = x[2]; first = false; }
        for (int k = 0; k < 3; k++) { float v = x0[k] + wrap(x[k] - x0[k], k); lo[k] = fminf(lo[k], v); hi[k] = fmaxf(hi[k], v); }
    }
    if (first) { bc[g] = make_float4(0, 0, 0, -1); bh[g] = make_float4(0, 0, 0, 0); return; }   // an empty group
    bc[g] = make_float4(0.5f * (lo[0] + hi[0]), 0.5f * (lo[1] + hi[1]), 0.5f * (lo[2] + hi[2]), 1);
    bh[g] = make_float4(0.5f * (hi[0] - lo[0]), 0.5f * (hi[1] - lo[1]), 0.5f * (hi[2] - lo[2]), 0);
}
// one warp a group: walk the neighbouring columns, keep every real atom within reach of the group's box.
// The exclusion byte comes from j's exception partners (excl CSR by ORIGINAL atom, partners as original atoms).
__global__ void buildLists(int ngroups, int ncol, float colw, float reach, const float4* bc, const float4* bh,
                           const int* colPadStart, const int* colPadEnd, const float4* spos, const int* slotAtom, const int* inv,
                           const int* exStart, const int* exList, int* list, uint8_t* lexcl, int* llen, int* overflow, bool half) {
    int g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, l = threadIdx.x & 31;
    if (g >= ngroups) return;
    float4 c = bc[g], h = bh[g];
    if (c.w < 0) { if (l == 0) llen[g] = 0; return; }
    const float r2max = reach * reach;
    int m = (int)ceilf((reach + fmaxf(h.x, h.y)) / colw) + 1;      // columns either side worth visiting
    m = min(m, (ncol - 1) / 2);
    int ccx = min(ncol - 1, max(0, (int)(c.x / colw))), ccy = min(ncol - 1, max(0, (int)(c.y / colw)));
    int count = 0;
    for (int ox = -m; ox <= m; ox++) for (int oy = -m; oy <= m; oy++) {
        int cx = (ccx + ox + ncol) % ncol, cy = (ccy + oy + ncol) % ncol, col = cx * ncol + cy;
        // the column's xy rectangle against the box: skip whole columns out of reach
        float rx = (cx + 0.5f) * colw, ry = (cy + 0.5f) * colw;
        float dx = fmaxf(0.f, fabsf(wrap(rx - c.x, 0)) - h.x - 0.5f * colw), dy = fmaxf(0.f, fabsf(wrap(ry - c.y, 1)) - h.y - 0.5f * colw);
        if (dx * dx + dy * dy >= r2max) continue;
        for (int s0 = colPadStart[col]; s0 < colPadEnd[col]; s0 += 32) {
            int s = s0 + l; bool keep = false;
            uint32_t im = 0;                                         // the group atoms within reach of this j
            if (s < colPadEnd[col] && slotAtom[s] >= 0 && (!half || s / GS >= g)) {
                float4 p = spos[s];
                float ex = fmaxf(0.f, fabsf(wrap(p.x - c.x, 0)) - h.x), ey = fmaxf(0.f, fabsf(wrap(p.y - c.y, 1)) - h.y),
                      ez = fmaxf(0.f, fabsf(wrap(p.z - c.z, 2)) - h.z);
                if (ex * ex + ey * ey + ez * ez < r2max) {
                    for (int a = 0; a < GS; a++) {
                        int si = g * GS + a; if (slotAtom[si] < 0) continue;
                        float4 q = spos[si];
                        float dx = wrap(q.x - p.x, 0), dy = wrap(q.y - p.y, 1), dz = wrap(q.z - p.z, 2);
                        if (dx * dx + dy * dy + dz * dz < r2max) im |= 1u << a;
                    }
                    uint8_t e = 0;
                    if (s / GS == g) e |= half ? ((2u << (s % GS)) - 1) : (1u << (s % GS));   // itself (half: and every i after it)
                    int o = slotAtom[s];
                    for (int k = exStart[o]; k < exStart[o + 1]; k++) { int ps = inv[exList[k]]; if (ps / GS == g) e |= 1u << (ps % GS); }
                    im &= ~(uint32_t)e;
                    keep = im != 0;
                }
            }
            unsigned b = __ballot_sync(0xffffffffu, keep);
            if (keep) {
                int at = count + __popc(b & ((1u << l) - 1));
                float4 p = spos[s];
                int sx = -(int)rintf((p.x - c.x) * PC.invL[0]), sy = -(int)rintf((p.y - c.y) * PC.invL[1]), sz = -(int)rintf((p.z - c.z) * PC.invL[2]);
                if (at < LCAP) { list[(size_t)g * LCAP + at] = (s << 5) | ((sx + 1) * 9 + (sy + 1) * 3 + (sz + 1)); lexcl[(size_t)g * LCAP + at] = (uint8_t)im; }
            }
            count += __popc(b);
        }
    }
    if (l == 0) { llen[g] = min(count, LCAP); if (count > LCAP) atomicMax(overflow, count); }
}

// each group's entries ordered by their interact byte (a counting sort, a block a group)
__global__ void sortLists(int ngroups, int* list, uint8_t* lbyte, const int* llen) {
    __shared__ int cnt[256]; __shared__ int ent[LCAP]; __shared__ uint8_t by[LCAP];
    const int g = blockIdx.x; if (g >= ngroups) return;
    const int len = llen[g];
    int* L_ = list + (size_t)g * LCAP; uint8_t* B_ = lbyte + (size_t)g * LCAP;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) cnt[i] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < len; i += blockDim.x) { ent[i] = L_[i]; by[i] = B_[i]; atomicAdd(&cnt[by[i]], 1); }
    __syncthreads();
    if (threadIdx.x == 0) { int run = 0; for (int k = 0; k < 256; k++) { int c = cnt[k]; cnt[k] = run; run += c; } }
    __syncthreads();
    for (int i = threadIdx.x; i < len; i += blockDim.x) { int at = atomicAdd(&cnt[by[i]], 1); L_[at] = ent[i]; B_[at] = by[i]; }
}

// The half list, transposed: lane l takes list entry l of each 32 and walks the group's 8 i atoms (read from shared
// memory, the same address in every lane: a broadcast). j's force stays in the lane; the 8 i forces accumulate in each
// lane and are summed across the warp once at the end (24 values), instead of a reduction every step.
template <bool ENERGY>
__global__ void __launch_bounds__(128) groupForcesT(int ngroups, int nchunk, int chunk, const int* list, const uint8_t* lexcl, const int* llen,
                                                    const float4* spos, const float2* slj, const int* slotAtom,
                                                    float4* force, double* energy) {
    __shared__ float4 shift[27];
    __shared__ float4 ip[4][GS]; __shared__ float2 il[4][GS];
    const int wl = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (threadIdx.x < 27) {
        int k = threadIdx.x;
        shift[k] = make_float4((k / 9 - 1) * PC.L[0], (k / 3 % 3 - 1) * PC.L[1], (k % 3 - 1) * PC.L[2], 0.f);
    }
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, g = w / nchunk, c0 = (w % nchunk) * chunk;
    if (g < ngroups && l < GS) {
        float4 p = spos[g * GS + l]; p.w *= PC.k_coul;
        ip[wl][l] = p; il[wl][l] = slj[g * GS + l];
    }
    __syncthreads();
    if (g >= ngroups) return;
    const int len = min(llen[g], c0 + chunk);
    if (c0 >= len) return;
    const int* L_ = list + (size_t)g * LCAP; const uint8_t* E_ = lexcl + (size_t)g * LCAP;
    float fi[GS][3];
#pragma unroll
    for (int a = 0; a < GS; a++) fi[a][0] = fi[a][1] = fi[a][2] = 0;
    float e = 0;
    // the next entry's j is loaded before this one is computed (the kernel waited on these gathers: long-scoreboard
    // stalls first, with a third of the warps resident on DHFR)
    int k = c0 + l;
    int ent = k < len ? __ldg(L_ + k) : 0; unsigned exn = k < len ? __ldg(E_ + k) : 0u;
    float4 pjn = __ldg(spos + (ent >> 5)); float2 ljn = __ldg(slj + (ent >> 5));
    for (; k < len; k += 32) {
        const int sj = ent >> 5; float4 sh = shift[ent & 31];
        float4 pj = pjn; float2 lj = ljn; const unsigned ex = exn;
        if (k + 32 < len) { ent = __ldg(L_ + k + 32); exn = __ldg(E_ + k + 32); pjn = __ldg(spos + (ent >> 5)); ljn = __ldg(slj + (ent >> 5)); }
        pj.x += sh.x; pj.y += sh.y; pj.z += sh.z;          // j's image near the group
        float gx = 0, gy = 0, gz = 0;
#pragma unroll
        for (int a = 0; a < GS; a++) {
            if (!((ex >> a) & 1u)) continue;                   // not within reach, or an exception (nearly uniform: sorted)
            float4 pi = ip[wl][a];
            float dx = pi.x - pj.x, dy = pi.y - pj.y, dz = pi.z - pj.z;
            float r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < PC.rc2) {
                float2 li = il[wl][a];
                float ir = rsqrtf(r2), ir2 = ir * ir, u = r2 * PC.inv_rc * PC.inv_rc;
                float qq = pi.w * pj.w;
                float dpg = horner<NPG - 1>(PC.dpg, u);
                float sg = li.x + lj.x, ep = li.y * lj.y;
                float sr2 = sg * sg * ir2, sr6 = sr2 * sr2 * sr2;
                if (ENERGY) e += qq * (ir - horner<NPG>(PC.pg, u) * PC.inv_rc) + 4.f * ep * (sr6 * sr6 - sr6);
                float fr = qq * (ir * ir2 + dpg * PC.two_inv_rc3) + 24.f * ep * (2.f * sr6 * sr6 - sr6) * ir2;
                fi[a][0] += fr * dx; fi[a][1] += fr * dy; fi[a][2] += fr * dz;
                gx += fr * dx; gy += fr * dy; gz += fr * dz;
            }
        }
        if (gx != 0.f || gy != 0.f || gz != 0.f) { atomicAdd(&force[sj].x, -gx); atomicAdd(&force[sj].y, -gy); atomicAdd(&force[sj].z, -gz); }
    }
#pragma unroll
    for (int a = 0; a < GS; a++)
#pragma unroll
        for (int c = 0; c < 3; c++) {
            float v = fi[a][c];
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            fi[a][c] = v;
        }
    if (l < GS) {
        float vx = 0, vy = 0, vz = 0;
#pragma unroll
        for (int a = 0; a < GS; a++) if (a == l) { vx = fi[a][0]; vy = fi[a][1]; vz = fi[a][2]; }
        atomicAdd(&force[g * GS + l].x, vx); atomicAdd(&force[g * GS + l].y, vy); atomicAdd(&force[g * GS + l].z, vz);
    }
    if (ENERGY) {
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if (l == 0) atomicAdd(energy, (double)e);
    }
}

}  // namespace omm
