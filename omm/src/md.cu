// omm-md: molecular dynamics on an exported OpenMM system, NVT, Langevin middle integration - OpenMM's physics, omm's
// kernels. The nonbonded force is ESP (nonbonded.cuh), the bonded ones OpenMM's forms (bonded.cuh), the integrator and
// constraints integrate.cuh.
//
//   nvcc -O3 -std=c++17 -arch=sm_80 -o omm/omm-md omm/src/md.cu -lcufft        (CUDA 12.4 or later: graph conditionals)
//   omm/omm-md --system=<file.ommsys> [--steps=10000] [--dt=0.002] [--temperature=300] [--friction=1] [--seed=1]
//              [--graph=10] [--report=1000] [--tolerance=1e-5] [--check]
//              [nonbonded: --skin=0.1 --resort=4 --c=9.99 --P=5 --c1=12 --col=0.45 --nf=N]
//
// --check: forces at the starting positions against OpenMM's (the export's references), and nothing else.
// The list is rebuilt when an atom has moved past half the skin since the last rebuild (OpenMM's criterion: no pair
// outside cutoff + skin at the rebuild can be inside the cutoff before the next), decided on the device every step: a
// graph conditional runs the rebuild or skips it, with no trip to the host. --graph steps are one CUDA graph, replayed.
#include "nonbonded.cuh"
#include "bonded.cuh"
#include "integrate.cuh"
#include <chrono>
#include <cstring>
#include <random>
#include <string>
#include <numeric>

using namespace omm;

// the rebuild's condition: an atom has moved past half the skin since the last rebuild
// (it also starts the step: the step counter the noise is keyed on, the flag cleared, the next momentum sum zeroed)
// a rebuild is full (atoms re-sorted into columns) every `resort`-th time, a relist otherwise
__global__ void setCondition(cudaGraphConditionalHandle hFull, cudaGraphConditionalHandle hList, int resort, int* moved,
                             unsigned long long* count, unsigned long long* step, double* Pnext) {
    unsigned v = *moved ? 1u : 0u;
    bool full = v && (*count % resort == resort - 1);
    cudaGraphSetConditional(hFull, full ? 1u : 0u);
    cudaGraphSetConditional(hList, v && !full ? 1u : 0u);
    if (v) *count += 1;
    *moved = 0; *step += 1; Pnext[0] = Pnext[1] = Pnext[2] = 0;
}

int main(int argc, char** argv) {
    std::string sys_path; NonbondedParams prm;
    long long steps = 10000; int K = 10, report = 1000; double dt = 0.002, T = 300, gamma = 1.0, tol = 1e-5; unsigned seed = 1; bool check = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&](const char* k) { size_t m = strlen(k); return a.compare(0, m, k) == 0 ? a.substr(m) : std::string(); };
        if (!val("--system=").empty()) sys_path = val("--system=");
        else if (!val("--steps=").empty()) steps = std::stoll(val("--steps="));
        else if (!val("--dt=").empty()) dt = std::stod(val("--dt="));
        else if (!val("--temperature=").empty()) T = std::stod(val("--temperature="));
        else if (!val("--friction=").empty()) gamma = std::stod(val("--friction="));
        else if (!val("--seed=").empty()) seed = std::stoul(val("--seed="));
        else if (!val("--graph=").empty()) K = std::stoi(val("--graph="));
        else if (!val("--report=").empty()) report = std::stoi(val("--report="));
        else if (!val("--tolerance=").empty()) tol = std::stod(val("--tolerance="));
        else if (a == "--check") check = true;
        else if (!val("--skin=").empty()) prm.skin = std::stod(val("--skin="));
        else if (!val("--resort=").empty()) prm.resort = std::stoi(val("--resort="));
        else if (!val("--c=").empty()) prm.c = std::stod(val("--c="));
        else if (!val("--P=").empty()) prm.P = std::stoi(val("--P="));
        else if (!val("--c1=").empty()) prm.c1 = std::stod(val("--c1="));
        else if (!val("--col=").empty()) prm.colw = std::stod(val("--col="));
        else if (!val("--nf=").empty()) prm.nf = std::stoi(val("--nf="));
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    if (sys_path.empty()) { fprintf(stderr, "--system=<file.ommsys> is required\n"); return 1; }
    if (report % K) { fprintf(stderr, "--report must be a multiple of --graph\n"); return 1; }
    if (K % 2) { fprintf(stderr, "--graph must be even (the momentum sums alternate)\n"); return 1; }
    HostSystem hs = HostSystem::load(sys_path);
    if (!hs.full) { fprintf(stderr, "%s has no bonded terms or masses: re-export it with omm/tools/export_system.py\n", sys_path.c_str()); return 1; }
    const int n = hs.n;
    Nonbonded nb; nb.setup(hs, prm);

    // bonded terms
    std::vector<BondTerm> hb; std::vector<AngleTerm> ha; std::vector<TorsionTerm> ht;
    for (size_t k = 0; k < hs.bi.size(); k++) hb.push_back({hs.bi[k], hs.bj[k], (float)hs.br0[k], (float)hs.bk[k]});
    for (size_t k = 0; k < hs.ai.size(); k++) ha.push_back({hs.ai[k], hs.aj[k], hs.ak[k], (float)hs.at0[k], (float)hs.akk[k]});
    for (size_t k = 0; k < hs.ti.size(); k++) ht.push_back({hs.ti[k], hs.tj[k], hs.tk[k], hs.tl[k], hs.tn[k], (float)hs.tph[k], (float)hs.tkk[k]});
    const int nB = hb.size(), nA = ha.size(), nT = ht.size(), nBonded = nB + nA + nT;
    BondTerm* dB; AngleTerm* dA; TorsionTerm* dT;
    CK(cudaMalloc(&dB, std::max(1, nB) * sizeof(BondTerm))); CK(cudaMalloc(&dA, std::max(1, nA) * sizeof(AngleTerm))); CK(cudaMalloc(&dT, std::max(1, nT) * sizeof(TorsionTerm)));
    CK(cudaMemcpy(dB, hb.data(), nB * sizeof(BondTerm), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dA, ha.data(), nA * sizeof(AngleTerm), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dT, ht.data(), nT * sizeof(TorsionTerm), cudaMemcpyHostToDevice));

    // constraint clusters: connected components of the constraint graph
    std::vector<int> parent(n); std::iota(parent.begin(), parent.end(), 0);
    std::function<int(int)> root = [&](int a) { while (parent[a] != a) a = parent[a] = parent[parent[a]]; return a; };
    for (size_t k = 0; k < hs.ci.size(); k++) parent[root(hs.ci[k])] = root(hs.cj[k]);
    std::vector<int> clusterOf(n, -1); std::vector<Cluster> hc;
    for (size_t k = 0; k < hs.ci.size(); k++) {
        int r = root(hs.ci[k]);
        if (clusterOf[r] < 0) { clusterOf[r] = hc.size(); Cluster C{}; C.na = 0; C.nc = 0; hc.push_back(C); }
        Cluster& C = hc[clusterOf[r]];
        auto local = [&](int a) { for (int t = 0; t < C.na; t++) if (C.atom[t] == a) return t;
                                  if (C.na == 4) { fprintf(stderr, "a constraint cluster of more than 4 atoms (atom %d)\n", a); exit(1); }
                                  C.atom[C.na] = a; return C.na++; };
        if (C.nc == 3) { fprintf(stderr, "a constraint cluster of more than 3 constraints (atoms %d, %d)\n", hs.ci[k], hs.cj[k]); exit(1); }
        int p = local(hs.ci[k]), q = local(hs.cj[k]);
        C.ca[C.nc] = p; C.cb[C.nc] = q; C.d2[C.nc] = hs.cd[k] * hs.cd[k]; C.nc++;
    }
    // waters: three atoms, three constraints, two of one length meeting at the oxygen - SETTLE
    for (Cluster& C : hc) {
        C.water = 0;
        if (C.na != 3 || C.nc != 3) continue;
        int deg[3] = {0, 0, 0}; for (int k = 0; k < 3; k++) { deg[C.ca[k]]++; deg[C.cb[k]]++; }
        int o = -1; for (int t = 0; t < 3; t++) if (hs.mass[C.atom[t]] > 10) o = t;
        if (o < 0) continue;
        double dOH = -1, dHH = -1; bool ok = true;
        for (int k = 0; k < 3; k++) {
            double d = std::sqrt(C.d2[k]);
            if (C.ca[k] == o || C.cb[k] == o) { if (dOH < 0) dOH = d; else if (std::fabs(d - dOH) > 1e-9) ok = false; }
            else dHH = d;
        }
        int h1 = (o + 1) % 3, h2 = (o + 2) % 3;
        if (!ok || dHH < 0 || std::fabs(hs.mass[C.atom[h1]] - hs.mass[C.atom[h2]]) > 1e-9) continue;
        int at[3] = {C.atom[o], C.atom[h1], C.atom[h2]};
        // re-index the constraints for the new atom order
        for (int k = 0; k < 3; k++) { auto rm = [&](int t) { return t == o ? 0 : (t == h1 ? 1 : 2); }; C.ca[k] = rm(C.ca[k]); C.cb[k] = rm(C.cb[k]); }
        C.atom[0] = at[0]; C.atom[1] = at[1]; C.atom[2] = at[2];
        C.water = 1; C.dOH = dOH; C.dHH = dHH;
    }
    const int nCl = hc.size();
    int nWater = 0; for (auto& C : hc) nWater += C.water;
    // units for the fused step: every cluster, then every atom in none
    std::vector<Cluster> hu = hc;
    { std::vector<char> inCl(n, 0); for (auto& C : hc) for (int a = 0; a < C.na; a++) inCl[C.atom[a]] = 1;
      for (int i = 0; i < n; i++) if (!inCl[i]) { Cluster U{}; U.atom[0] = i; U.na = 1; U.nc = 0; U.water = 0; hu.push_back(U); } }
    const int nU = hu.size();
    Cluster* dU; CK(cudaMalloc(&dU, nU * sizeof(Cluster))); CK(cudaMemcpy(dU, hu.data(), nU * sizeof(Cluster), cudaMemcpyHostToDevice));
    Cluster* dC; CK(cudaMalloc(&dC, std::max(1, nCl) * sizeof(Cluster))); CK(cudaMemcpy(dC, hc.data(), nCl * sizeof(Cluster), cudaMemcpyHostToDevice));

    // state
    std::vector<double> invm(n), totalMass(1, 0);
    for (int i = 0; i < n; i++) { invm[i] = hs.mass[i] > 0 ? 1 / hs.mass[i] : 0; totalMass[0] += hs.mass[i]; }
    const double kB = 0.00831446261815324;     // kJ/mol/K
    std::vector<double3> hv(n);
    { std::mt19937_64 rng(seed); std::normal_distribution<double> N(0, 1); double px = 0, py = 0, pz = 0;
      for (int i = 0; i < n; i++) { double s = invm[i] > 0 ? std::sqrt(kB * T * invm[i]) : 0; hv[i] = make_double3(s * N(rng), s * N(rng), s * N(rng));
                                    px += hs.mass[i] * hv[i].x; py += hs.mass[i] * hv[i].y; pz += hs.mass[i] * hv[i].z; }
      for (int i = 0; i < n; i++) { hv[i].x -= px / totalMass[0]; hv[i].y -= py / totalMass[0]; hv[i].z -= pz / totalMass[0]; } }
    double3 *x, *xp, *xu, *v; double *dinvm, *dmass, *dq, *mom, *ke, *P; float4 *posq, *f; unsigned long long* step;
    CK(cudaMalloc(&x, n * sizeof(double3))); CK(cudaMalloc(&xp, n * sizeof(double3))); CK(cudaMalloc(&xu, n * sizeof(double3))); CK(cudaMalloc(&v, n * sizeof(double3)));
    CK(cudaMalloc(&dinvm, n * 8)); CK(cudaMalloc(&dmass, n * 8)); CK(cudaMalloc(&dq, n * 8)); CK(cudaMalloc(&mom, 3 * 8)); CK(cudaMalloc(&P, 6 * 8)); CK(cudaMemset(P, 0, 6 * 8)); CK(cudaMalloc(&ke, 8));
    CK(cudaMalloc(&posq, n * sizeof(float4))); CK(cudaMalloc(&f, n * sizeof(float4))); CK(cudaMalloc(&step, 8)); CK(cudaMemset(step, 0, 8));
    { std::vector<double3> hx(n); std::vector<float4> hp(n);
      for (int i = 0; i < n; i++) { hx[i] = make_double3(hs.pos[3 * i], hs.pos[3 * i + 1], hs.pos[3 * i + 2]); hp[i] = make_float4(hx[i].x, hx[i].y, hx[i].z, hs.q[i]); }
      CK(cudaMemcpy(x, hx.data(), n * sizeof(double3), cudaMemcpyHostToDevice)); CK(cudaMemcpy(posq, hp.data(), n * sizeof(float4), cudaMemcpyHostToDevice)); }
    CK(cudaMemcpy(v, hv.data(), n * sizeof(double3), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dinvm, invm.data(), n * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dmass, hs.mass.data(), n * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dq, hs.q.data(), n * 8, cudaMemcpyHostToDevice));
    IntegratorConsts ic{}; ic.dt = dt; ic.a = std::exp(-gamma * dt); ic.kT = kB * T; ic.seed = seed; ic.tol = tol;
    for (int k = 0; k < 3; k++) ic.L[k] = hs.box[k];
    CK(cudaMemcpyToSymbol(IC, &ic, sizeof ic));
    const int dof = 3 * n - (int)hs.ci.size() - 3;
    printf("%d atoms, %d bonds, %d angles, %d torsions, %zu constraints in %d clusters (%d waters by SETTLE), %d degrees of freedom; mesh %d^3, skin %.2f nm\n",
           n, nB, nA, nT, hs.ci.size(), nCl, nWater, dof, nb.nf, prm.skin);

    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int B = 256, gN = (n + B - 1) / B, gC = (nCl + B - 1) / B, gBd = (nBonded + B - 1) / B;
    auto forcesAll = [&](bool withEnergy, double* bondedE) {
        CK(cudaMemsetAsync(f, 0, n * sizeof(float4), st));
        nb.gather(posq, st);
        nb.forces(withEnergy, st);
        if (withEnergy) { CK(cudaMemsetAsync(bondedE, 0, 8, st)); bondedForces<true><<<gBd, B, 0, st>>>(nB, dB, nA, dA, nT, dT, posq, f, bondedE); }
        else bondedForces<false><<<gBd, B, 0, st>>>(nB, dB, nA, dA, nT, dT, posq, f, nullptr);
        nb.addForces(f, st);
    };
    double* bondedE; CK(cudaMalloc(&bondedE, 8));
    nb.rebuild(posq, st);
    // the starting velocities obey the constraints
    constrainVelocities<<<gC, B, 0, st>>>(nCl, dC, x, dinvm, v);

    if (check) {
        forcesAll(true, bondedE); CK(cudaStreamSynchronize(st)); nb.checkFlags("check");
        std::vector<float4> hf(n); CK(cudaMemcpy(hf.data(), f, n * sizeof(float4), cudaMemcpyDeviceToHost));
        double en, eb; CK(cudaMemcpy(&en, nb.energy, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&eb, bondedE, 8, cudaMemcpyDeviceToHost));
        en += nb.eSelf + nb.eBg;
        // bonded alone, against OpenMM's all-force minus its nonbonded
        CK(cudaMemset(f, 0, n * sizeof(float4)));
        bondedForces<false><<<gBd, B>>>(nB, dB, nA, dA, nT, dT, posq, f, nullptr);
        std::vector<float4> hfb(n); CK(cudaMemcpy(hfb.data(), f, n * sizeof(float4), cudaMemcpyDeviceToHost));
        double s1 = 0, s2 = 0, b1 = 0, b2 = 0;
        for (int i = 0; i < n; i++) {
            double r[3] = {hs.all_force[3 * i], hs.all_force[3 * i + 1], hs.all_force[3 * i + 2]}, g[3] = {hf[i].x, hf[i].y, hf[i].z};
            double gb[3] = {hfb[i].x, hfb[i].y, hfb[i].z};
            for (int k = 0; k < 3; k++) {
                s1 += (g[k] - r[k]) * (g[k] - r[k]); s2 += r[k] * r[k];
                double rb = r[k] - hs.ref_force[3 * i + k]; b1 += (gb[k] - rb) * (gb[k] - rb); b2 += rb * rb;
            }
        }
        printf("bonded vs OpenMM: energy %.3f vs %.3f kJ/mol, force rel RMS %.2e\n", eb, hs.all_energy - hs.ref_energy, std::sqrt(b1 / b2));
        printf("all forces vs OpenMM: energy %.3f vs %.3f kJ/mol (diff %+.3f), force rel RMS %.2e\n", en + eb, hs.all_energy, en + eb - hs.all_energy, std::sqrt(s1 / s2));
        return 0;
    }

    // K steps as one graph; each step asks the device whether the list is still good and rebuilds through a conditional
    cudaStream_t sb; CK(cudaStreamCreateWithFlags(&sb, cudaStreamNonBlocking));
    unsigned long long* nrebuild; CK(cudaMalloc(&nrebuild, 8)); CK(cudaMemset(nrebuild, 0, 8));
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int s = 0; s < K; s++) {
        double* Pprev = P + 3 * (s % 2); double* Pnext = P + 3 * ((s + 1) % 2);
        cudaStreamCaptureStatus cs; cudaGraph_t cg; const cudaGraphNode_t* deps; size_t ndeps;
        CK(cudaStreamGetCaptureInfo(st, &cs, nullptr, &cg, &deps, nullptr, &ndeps));
        cudaGraphConditionalHandle hF, hL;
        CK(cudaGraphConditionalHandleCreate(&hF, cg, 0, cudaGraphCondAssignDefault));
        CK(cudaGraphConditionalHandleCreate(&hL, cg, 0, cudaGraphCondAssignDefault));
        setCondition<<<1, 1, 0, st>>>(hF, hL, prm.resort, nb.moved, nrebuild, step, Pnext);
        for (int which = 0; which < 2; which++) {
            CK(cudaStreamGetCaptureInfo(st, &cs, nullptr, &cg, &deps, nullptr, &ndeps));
            cudaGraphNodeParams cp = {}; cp.type = cudaGraphNodeTypeConditional;
            cp.conditional.handle = which ? hL : hF; cp.conditional.type = cudaGraphCondTypeIf; cp.conditional.size = 1;
            cudaGraphNode_t cn; CK(cudaGraphAddNode(&cn, cg, deps, nullptr, ndeps, &cp));
            CK(cudaStreamUpdateCaptureDependencies(st, &cn, nullptr, 1, cudaStreamSetCaptureDependencies));
            CK(cudaStreamBeginCaptureToGraph(sb, cp.conditional.phGraph_out[0], nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed));
            if (which) nb.relist(posq, sb); else nb.rebuild(posq, sb);
            CK(cudaStreamEndCapture(sb, nullptr));
        }
        // the forces (the slot forces are read where they are by the step), then the step
        nb.gatherAndClear(posq, f, n, st);
        nb.extra = [&](cudaStream_t s2) { bondedForces<false><<<gBd, B, 0, s2>>>(nB, dB, nA, dA, nT, dT, posq, f, nullptr); };
        nb.forces(false, st, true);
        nb.extra = nullptr;
        StepArgs sa{nU, dU, x, v, dinvm, dmass, dq, f, nb.fslot, nb.inv, posq, nb.ref, (float)(0.25 * prm.skin * prm.skin), nb.moved, Pprev, Pnext, 1.0 / totalMass[0], step};
        stepUnits<<<(nU + 127) / 128, 128, 0, st>>>(sa);
    }
    CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
    auto measure = [&](double& pe, double& temp) {
        forcesAll(true, bondedE);
        CK(cudaMemsetAsync(ke, 0, 8, st)); kinetic<<<gN, B, 0, st>>>(n, v, dmass, ke);
        CK(cudaStreamSynchronize(st)); nb.checkFlags("run");
        double en, eb, k; CK(cudaMemcpy(&en, nb.energy, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&eb, bondedE, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&k, ke, 8, cudaMemcpyDeviceToHost));
        pe = en + nb.eSelf + nb.eBg + eb; temp = 2 * k / (dof * kB);
    };
    // warm up one report interval, then time the rest
    long long done = 0; double sumPE = 0, sumT = 0; int nrep = 0;
    { double pe, temp; measure(pe, temp); printf("step 0  potential %.1f kJ/mol  temperature %.2f K\n", pe, temp); }
    for (int r = 0; r < report / K; r++) CK(cudaGraphLaunch(ge, st));
    CK(cudaStreamSynchronize(st)); nb.checkFlags("warm-up"); done += report;
    auto t0 = std::chrono::steady_clock::now(); double tMeasure = 0;
    while (done < steps) {
        for (int r = 0; r < report / K; r++) CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        auto m0 = std::chrono::steady_clock::now();
        double pe, temp; measure(pe, temp); done += report;
        tMeasure += std::chrono::duration<double>(std::chrono::steady_clock::now() - m0).count();
        sumPE += pe; sumT += temp; nrep++;
        unsigned* cerr; static unsigned* cerrd = nullptr; if (!cerrd) CK(cudaMalloc(&cerrd, 4)); cerr = cerrd;
        CK(cudaMemset(cerr, 0, 4)); constraintError<<<gC, B>>>(nCl, dC, x, cerr); unsigned ce; CK(cudaMemcpy(&ce, cerr, 4, cudaMemcpyDeviceToHost));
        float cef; memcpy(&cef, &ce, 4);
        printf("step %lld  t %.1f ps  potential %.1f kJ/mol  temperature %.2f K  total %.1f kJ/mol  worst constraint %.1e\n", done, done * dt, pe, temp, pe + 0.5 * dof * kB * temp, cef);
        fflush(stdout);
    }
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() - tMeasure;
    long long timed = done - report;
    if (nrep) printf("mean potential %.1f kJ/mol, mean temperature %.2f K over %d reports\n", sumPE / nrep, sumT / nrep, nrep);
    unsigned long long hr; CK(cudaMemcpy(&hr, nrebuild, 8, cudaMemcpyDeviceToHost));
    printf("%lld steps in %.2f s: %.1f us a step, %.1f ns/day; the list rebuilt %llu times (every %.1f steps)\n",
           timed, wall, wall / timed * 1e6, timed * dt * 1e-3 * 86400 / wall, hr, (double)done / std::max(1ull, hr));
    return 0;
}
