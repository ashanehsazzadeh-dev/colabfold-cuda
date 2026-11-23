// The pair list and pair kernel: 8-atom groups against atom lists (full lists, no Newton's third law).
//
// Layout. Atoms are binned into xy COLUMNS (col nm wide), sorted by z inside a column, and each column is padded to a
// multiple of 8 slots, so a GROUP (8 consecutive slots) never straddles two columns and is compact: ~0.35 nm across.
// Padding slots hold no atom (valid = 0) and are never listed.
//
// Lists. A group lists every real atom within cutoff + skin of its bounding box (its own atoms included), with an
// exclusion byte per entry (bit k: the group's k-th atom must not pair with this one - an exception, or itself).
// Measured on DHFR (numpy, omm/ref): 35% of the evaluated slots are real pairs, against 6-9% for 32x32 cluster
// tiles in any ordering.
//
// Entries. entry = slot << 5 | code: code = (sx+1)*9 + (sy+1)*3 + (sz+1) names the periodic image of j that is near the
// group (j + s*L), found once at build, so the kernel subtracts instead of wrapping every pair (3 adds for 3 muls, 3
// roundings and 3 FMAs on the pipe the kernel is bound by).
//
// Kernel. One warp a group: lane l is i = slot 8g + (l & 7), stream s = l >> 3 takes list entries s, s+4, ...;
// the four streams' forces are summed by shuffle at the end and each i force is STORED once - no atomics, no j force.
#pragma once
#include "shortrange.cuh"     // PairConsts, PC, horner, wrap

namespace omm {

constexpr int GS = 8;             // atoms a group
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
                           const int* exStart, const int* exList, int* list, uint8_t* lexcl, int* llen, int* overflow) {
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
            if (s < colPadEnd[col] && slotAtom[s] >= 0) {
                float4 p = spos[s];
                float ex = fmaxf(0.f, fabsf(wrap(p.x - c.x, 0)) - h.x), ey = fmaxf(0.f, fabsf(wrap(p.y - c.y, 1)) - h.y),
                      ez = fmaxf(0.f, fabsf(wrap(p.z - c.z, 2)) - h.z);
                keep = ex * ex + ey * ey + ez * ez < r2max;
            }
            unsigned b = __ballot_sync(0xffffffffu, keep);
            if (keep) {
                int at = count + __popc(b & ((1u << l) - 1));
                uint8_t e = 0;
                if ((s >> 3) == g) e |= 1u << (s & 7);                       // itself
                int o = slotAtom[s];
                for (int k = exStart[o]; k < exStart[o + 1]; k++) { int ps = inv[exList[k]]; if ((ps >> 3) == g) e |= 1u << (ps & 7); }
                float4 p = spos[s];
                int sx = -(int)rintf((p.x - c.x) * PC.invL[0]), sy = -(int)rintf((p.y - c.y) * PC.invL[1]), sz = -(int)rintf((p.z - c.z) * PC.invL[2]);
                if (at < LCAP) { list[(size_t)g * LCAP + at] = (s << 5) | ((sx + 1) * 9 + (sy + 1) * 3 + (sz + 1)); lexcl[(size_t)g * LCAP + at] = e; }
            }
            count += __popc(b);
        }
    }
    if (l == 0) { llen[g] = min(count, LCAP); if (count > LCAP) atomicMax(overflow, count); }
}

// ENERGY: also the energy (OpenMM asks for it on reporting steps only; a step's forces do not need it)
template <bool ENERGY>
__global__ void __launch_bounds__(128) groupForces(int ngroups, const int* list, const uint8_t* lexcl, const int* llen,
                                                   const float4* spos, const float2* slj, const int* slotAtom,
                                                   float4* force, double* energy) {
    __shared__ float4 shift[27];
    if (threadIdx.x < 27) {
        int k = threadIdx.x;
        shift[k] = make_float4((k / 9 - 1) * PC.L[0], (k / 3 % 3 - 1) * PC.L[1], (k % 3 - 1) * PC.L[2], 0.f);
    }
    __syncthreads();
    int g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, l = threadIdx.x & 31;
    if (g >= ngroups) return;
    const int ia = l & 7, stream = l >> 3, si = g * GS + ia;
    const float4 pi = spos[si]; const float2 li = slj[si];
    const float qi = pi.w * PC.k_coul;
    const int len = llen[g];
    const int* L_ = list + (size_t)g * LCAP; const uint8_t* E_ = lexcl + (size_t)g * LCAP;
    float fx = 0, fy = 0, fz = 0, e = 0;
    for (int k = stream; k < len; k += 4) {
        int ent = __ldg(L_ + k); unsigned ex = __ldg(E_ + k);
        int sj = ent >> 5; float4 sh = shift[ent & 31];
        float4 pj = __ldg(spos + sj); float2 lj = __ldg(slj + sj);
        float dx = (pi.x - pj.x) - sh.x, dy = (pi.y - pj.y) - sh.y, dz = (pi.z - pj.z) - sh.z;
        float r2 = dx * dx + dy * dy + dz * dz;
        if (!((ex >> ia) & 1u) && r2 < PC.rc2) {
            float ir = rsqrtf(r2), ir2 = ir * ir, u = r2 * PC.inv_rc * PC.inv_rc;
            float qq = qi * pj.w;
            float dpg = horner<NPG - 1>(PC.dpg, u);
            float sg = li.x + lj.x, ep = li.y * lj.y;
            float sr2 = sg * sg * ir2, sr6 = sr2 * sr2 * sr2;
            if (ENERGY) e += qq * (ir - horner<NPG>(PC.pg, u) * PC.inv_rc) + 4.f * ep * (sr6 * sr6 - sr6);
            float fr = qq * (ir * ir2 + dpg * PC.two_inv_rc3) + 24.f * ep * (2.f * sr6 * sr6 - sr6) * ir2;
            fx += fr * dx; fy += fr * dy; fz += fr * dz;
        }
    }
    fx += __shfl_xor_sync(0xffffffffu, fx, 8); fx += __shfl_xor_sync(0xffffffffu, fx, 16);
    fy += __shfl_xor_sync(0xffffffffu, fy, 8); fy += __shfl_xor_sync(0xffffffffu, fy, 16);
    fz += __shfl_xor_sync(0xffffffffu, fz, 8); fz += __shfl_xor_sync(0xffffffffu, fz, 16);
    if (stream == 0) force[si] = make_float4(fx, fy, fz, 0);
    if (ENERGY) {
        if (slotAtom[si] < 0) e = 0;
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if (l == 0) atomicAdd(energy, 0.5 * (double)e);          // a full list sees each pair twice
    }
}

}  // namespace omm
