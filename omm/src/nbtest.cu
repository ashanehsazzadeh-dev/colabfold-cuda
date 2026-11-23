// omm's nonbonded kernels on an exported system: forces written for the numpy reference to check, kernels timed.
//
//   nvcc -O3 -std=c++17 -arch=sm_80 -o omm/nbtest omm/src/nbtest.cu
//   omm/nbtest --system=<file.ommsys> [--c=9.99] [--degree=7] [--skin=0] [--col=0.45] [--chunk=<entries a warp>] [--out=<forces.bin>] [--reps=200]
//
// --out writes int32 n, then the short-range forces (pairs + exceptions) as float64 n*3 in the system's atom order,
// then that energy as float64.
#include "prolate.h"
#include "system.h"
#include "shortrange.cuh"
#include "pairlist.cuh"
#include <cstring>
#include <string>
#include <algorithm>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(1); } } while (0)

using namespace omm;

int main(int argc, char** argv) {
    std::string sys_path, out; double c = 9.99, skin = 0.0, colw_ = 0.45; const bool half = true; int chunk = LCAP; int degree = 7, reps = 200;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&](const char* k) { size_t n = strlen(k); return a.compare(0, n, k) == 0 ? a.substr(n) : std::string(); };
        if (!val("--system=").empty()) sys_path = val("--system=");
        else if (!val("--c=").empty()) c = std::stod(val("--c="));
        else if (!val("--degree=").empty()) degree = std::stoi(val("--degree="));
        else if (!val("--skin=").empty()) skin = std::stod(val("--skin="));
        else if (!val("--chunk=").empty()) chunk = std::stoi(val("--chunk="));
        else if (!val("--col=").empty()) colw_ = std::stod(val("--col="));
        else if (!val("--out=").empty()) out = val("--out=");
        else if (!val("--reps=").empty()) reps = std::stoi(val("--reps="));
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    if (sys_path.empty()) { fprintf(stderr, "--system=<file.ommsys> is required\n"); return 1; }
    HostSystem hs = HostSystem::load(sys_path);
    const int n = hs.n;
    if (!(hs.box[0] == hs.box[1] && hs.box[1] == hs.box[2])) { fprintf(stderr, "a cubic box only, for now\n"); return 1; }

    Prolate P(c, 48, degree);
    auto pg = P.pg();
    PairConsts pc{};
    pc.rc = hs.cutoff; pc.rc2 = hs.cutoff * hs.cutoff; pc.inv_rc = 1 / hs.cutoff; pc.two_inv_rc3 = 2 / (hs.cutoff * hs.cutoff * hs.cutoff);
    pc.k_coul = 138.935456f;
    for (int k = 0; k < 3; k++) { pc.L[k] = hs.box[k]; pc.invL[k] = 1 / hs.box[k]; }
    if ((int)pg.size() != NPG) { fprintf(stderr, "--degree must be %d (the kernels' compile-time NPG - 1)\n", NPG - 1); return 1; }
    for (int j = 0; j < NPG; j++) { pc.pg[j] = pg[j]; if (j) pc.dpg[j - 1] = j * pg[j]; }
    CK(cudaMemcpyToSymbol(PC, &pc, sizeof pc));

    std::vector<float4> hpos(n); std::vector<float2> hlj(n);
    for (int i = 0; i < n; i++) {
        hpos[i] = make_float4(hs.pos[3 * i], hs.pos[3 * i + 1], hs.pos[3 * i + 2], hs.q[i]);
        hlj[i] = make_float2(0.5 * hs.sig[i], std::sqrt(hs.eps[i]));
    }
    std::vector<float4> heprm(hs.nexc);
    for (int e = 0; e < hs.nexc; e++) heprm[e] = make_float4(hs.eqq[e], hs.esig[e], hs.eeps[e], 0);

    float4 *pos, *eprm; float2* lj; int *order, *idx, *inv, *ei, *ej; double* energy;
    CK(cudaMalloc(&pos, n * sizeof(float4))); CK(cudaMalloc(&lj, n * sizeof(float2)));
    CK(cudaMalloc(&order, n * 4)); CK(cudaMalloc(&idx, n * 4)); CK(cudaMalloc(&inv, n * 4));
    CK(cudaMalloc(&ei, hs.nexc * 4)); CK(cudaMalloc(&ej, hs.nexc * 4)); CK(cudaMalloc(&eprm, hs.nexc * sizeof(float4)));
    CK(cudaMalloc(&energy, 8));
    CK(cudaMemcpy(pos, hpos.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(lj, hlj.data(), n * sizeof(float2), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ei, hs.ei.data(), hs.nexc * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ej, hs.ej.data(), hs.nexc * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(eprm, heprm.data(), hs.nexc * sizeof(float4), cudaMemcpyHostToDevice));

    cudaEvent_t t0, t1; CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
    auto ms = [&]() { float m; CK(cudaEventSynchronize(t1)); CK(cudaEventElapsedTime(&m, t0, t1)); return m; };

    // ---- the list (version 2: columns, 8-atom groups, atom lists)
    // exception partners of each ORIGINAL atom (both directions), host CSR
    std::vector<int> exStartH(n + 1, 0), exListH(2 * (size_t)hs.nexc);
    for (int e = 0; e < hs.nexc; e++) { exStartH[hs.ei[e] + 1]++; exStartH[hs.ej[e] + 1]++; }
    for (int i = 0; i < n; i++) exStartH[i + 1] += exStartH[i];
    { std::vector<int> fill(exStartH.begin(), exStartH.end() - 1);
      for (int e = 0; e < hs.nexc; e++) { exListH[fill[hs.ei[e]]++] = hs.ej[e]; exListH[fill[hs.ej[e]]++] = hs.ei[e]; } }
    int *exStart, *exList; CK(cudaMalloc(&exStart, (n + 1) * 4)); CK(cudaMalloc(&exList, exListH.size() * 4));
    CK(cudaMemcpy(exStart, exStartH.data(), (n + 1) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(exList, exListH.data(), exListH.size() * 4, cudaMemcpyHostToDevice));

    const int ncol = std::max(1, (int)(hs.box[0] / colw_)); const float colw = hs.box[0] / ncol, reach = hs.cutoff + skin;
    const int ncols = ncol * ncol;
    // slots: at most n + 7 a column
    const int maxSlots = n + (GS - 1) * ncols, maxGroups = maxSlots / GS;
    unsigned long long *ckey, *cskey; int *colCount, *colPad, *colStart, *colPadStart, *colPadEnd, *slotAtom, *list, *llen, *ovf;
    float4 *gbc, *gbh, *sposv; float2* sljv; uint8_t* lexcl;
    CK(cudaMalloc(&ckey, n * 8)); CK(cudaMalloc(&cskey, n * 8));
    CK(cudaMalloc(&colCount, ncols * 4)); CK(cudaMalloc(&colPad, ncols * 4)); CK(cudaMalloc(&colStart, ncols * 4));
    CK(cudaMalloc(&colPadStart, ncols * 4)); CK(cudaMalloc(&colPadEnd, ncols * 4));
    CK(cudaMalloc(&slotAtom, maxSlots * 4)); CK(cudaMalloc(&sposv, maxSlots * sizeof(float4))); CK(cudaMalloc(&sljv, maxSlots * sizeof(float2)));
    CK(cudaMalloc(&gbc, maxGroups * sizeof(float4))); CK(cudaMalloc(&gbh, maxGroups * sizeof(float4)));
    CK(cudaMalloc(&list, (size_t)maxGroups * LCAP * 4)); CK(cudaMalloc(&lexcl, (size_t)maxGroups * LCAP)); CK(cudaMalloc(&llen, maxGroups * 4));
    CK(cudaMalloc(&ovf, 4));
    float4* forcev; CK(cudaMalloc(&forcev, maxSlots * sizeof(float4)));
    void* tmp = nullptr; size_t tmpb = 0, t2 = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, tmpb, ckey, cskey, idx, order, n);
    cub::DeviceScan::ExclusiveSum(nullptr, t2, colCount, colStart, ncols); tmpb = std::max(tmpb, t2);
    CK(cudaMalloc(&tmp, tmpb));
    auto build = [&]() {
        CK(cudaMemsetAsync(colCount, 0, ncols * 4)); CK(cudaMemsetAsync(slotAtom, 0xff, maxSlots * 4)); CK(cudaMemsetAsync(ovf, 0, 4));
        CK(cudaMemsetAsync(sposv, 0, maxSlots * sizeof(float4))); CK(cudaMemsetAsync(sljv, 0, maxSlots * sizeof(float2)));
        columnKeys<<<(n + 255) / 256, 256>>>(n, pos, ncol, colw, ckey, idx, colCount);
        size_t tb = tmpb; cub::DeviceRadixSort::SortPairs(tmp, tb, ckey, cskey, idx, order, n);
        tb = tmpb; cub::DeviceScan::ExclusiveSum(tmp, tb, colCount, colStart, ncols);
        padColumns<<<(ncols + 255) / 256, 256>>>(ncols, colCount, colPad);
        tb = tmpb; cub::DeviceScan::ExclusiveSum(tmp, tb, colPad, colPadStart, ncols);
        columnEnds<<<(ncols + 255) / 256, 256>>>(ncols, colPadStart, colPad, colPadEnd);
        placeSlots<<<(n + 255) / 256, 256>>>(n, cskey, order, colStart, colPadStart, pos, lj, sposv, sljv, inv, slotAtom);
        groupBoxes<<<(maxGroups + 127) / 128, 128>>>(maxGroups, sposv, slotAtom, gbc, gbh);
        buildLists<<<(maxGroups * 32 + 127) / 128, 128>>>(maxGroups, ncol, colw, reach, gbc, gbh, colPadStart, colPadEnd, sposv, slotAtom, inv,
                                                          exStart, exList, list, lexcl, llen, ovf, half);
    };
    build(); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    CK(cudaEventRecord(t0)); for (int r = 0; r < 20; r++) build(); CK(cudaEventRecord(t1)); float tlist = ms() / 20;
    int of; CK(cudaMemcpy(&of, ovf, 4, cudaMemcpyDeviceToHost));
    if (of) { fprintf(stderr, "a group's list needs %d entries, past LCAP %d\n", of, LCAP); return 1; }
    std::vector<int> hl(maxGroups); CK(cudaMemcpy(hl.data(), llen, maxGroups * 4, cudaMemcpyDeviceToHost));
    long long tot = 0; int mx = 0, ng = 0; for (int v : hl) { tot += v; mx = std::max(mx, v); ng += v > 0; }
    printf("%d atoms, %d columns of %.3f nm, %d groups, list %lld entries (mean %.0f, max %d; %.1f M slot evaluations), rebuild %.1f us\n",
           n, ncols, colw, ng, tot, (double)tot / ng, mx, tot * GS / 1e6, tlist * 1e3);

    const int nchunk = (LCAP + chunk - 1) / chunk;
    // ---- forces
    auto run = [&]() {
        CK(cudaMemsetAsync(energy, 0, 8));
        CK(cudaMemsetAsync(forcev, 0, maxSlots * sizeof(float4)));
        groupForcesT<true><<<(maxGroups * nchunk * 32 + 127) / 128, 128>>>(maxGroups, nchunk, chunk, list, lexcl, llen, sposv, sljv, slotAtom, forcev, energy);
        exceptionForces<<<(hs.nexc + 255) / 256, 256>>>(hs.nexc, ei, ej, eprm, inv, sposv, forcev, energy);
    };
    run(); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    std::vector<float4> sf(maxSlots); std::vector<int> hinv(n); double en;
    CK(cudaMemcpy(sf.data(), forcev, maxSlots * sizeof(float4), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hinv.data(), inv, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&en, energy, 8, cudaMemcpyDeviceToHost));
    printf("short-range energy %.3f kJ/mol\n", en);
    if (!out.empty()) {
        FILE* f = fopen(out.c_str(), "wb"); fwrite(&n, 4, 1, f);
        std::vector<double> F(3 * (size_t)n);
        for (int i = 0; i < n; i++) { float4 v = sf[hinv[i]]; F[3 * i] = v.x; F[3 * i + 1] = v.y; F[3 * i + 2] = v.z; }
        fwrite(F.data(), 8, F.size(), f); fwrite(&en, 8, 1, f); fclose(f);
    }
    CK(cudaEventRecord(t0));
    for (int r = 0; r < reps; r++)
        groupForcesT<false><<<(maxGroups * nchunk * 32 + 127) / 128, 128>>>(maxGroups, nchunk, chunk, list, lexcl, llen, sposv, sljv, slotAtom, forcev, energy);
    CK(cudaEventRecord(t1)); float tp = ms() / reps;
    CK(cudaEventRecord(t0));
    for (int r = 0; r < reps; r++) exceptionForces<<<(hs.nexc + 255) / 256, 256>>>(hs.nexc, ei, ej, eprm, inv, sposv, forcev, energy);
    CK(cudaEventRecord(t1)); float te = ms() / reps;
    CK(cudaEventRecord(t0));
    for (int r = 0; r < reps; r++)
        groupForcesT<true><<<(maxGroups * nchunk * 32 + 127) / 128, 128>>>(maxGroups, nchunk, chunk, list, lexcl, llen, sposv, sljv, slotAtom, forcev, energy);
    CK(cudaEventRecord(t1)); float tpe = ms() / reps;
    printf("pair kernel %.1f us (with energy %.1f), exceptions %.1f us\n", tp * 1e3, tpe * 1e3, te * 1e3);
    return 0;
}
