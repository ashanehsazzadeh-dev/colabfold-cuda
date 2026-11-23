// OmmLangevinMiddleIntegrator (OmmIntegrator.h): included by OmmForce.cu, one library.
#include "OmmIntegrator.h"
#include "../src/integrate.cuh"
#include "openmm/cuda/CudaQueue.h"

namespace OmmPlugin {

// ---- the kernel's device side
// every atom's internal index: computed when OpenMM may have reordered its arrays (a run's start, a reorder), not a step
__global__ void ommInternal(int n, const int* atomIndex, int* internal) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) internal[atomIndex[k]] = k;
}
// the noise's step counter moved on past a run of steps (each step's own is the counter plus its place in the run)
__global__ void ommAdvance(unsigned long long* step, int by) { *step += by; }
// one LangevinMiddle step a unit (a water, a star, a lone atom) on OpenMM's arrays: positions posq + correction (mixed
// precision; double: posq alone), velocities velm.xyz, forces in 64-bit fixed point. As omm-md's stepUnits, without its
// list bookkeeping (the force does its own) or its momentum removal (OpenMM's CMMotionRemover does that).
template <typename P>
__global__ void ommIntegrate(int nunits, const omm::Cluster* units, const int* internal, P* posq, float4* corr, double4* velm,
                             const long long* force, int padded, const double* invm, const unsigned long long* stepPtr, int stepOffset) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x; if (u >= nunits) return;
    const omm::Cluster C = units[u];
    double3 x0[4], v0[4], xp[4], xu[4]; double w[4]; int k4[4];
    const unsigned long long st = *stepPtr + stepOffset + 1;
    const double scale = 1.0 / 4294967296.0;
#pragma unroll
    for (int a = 0; a < 4; a++) {
        w[a] = 0; x0[a] = v0[a] = make_double3(0, 0, 0); k4[a] = 0;
        if (a < C.na) {
            const int i = C.atom[a], k = internal[i]; k4[a] = k;
            const P p = posq[k]; double3 x = make_double3(p.x, p.y, p.z);
            if (corr) { const float4 c = corr[k]; x.x += c.x; x.y += c.y; x.z += c.z; }
            x0[a] = x; const double4 vm = velm[k]; w[a] = invm[i];
            double3 vv = make_double3(vm.x, vm.y, vm.z);
            if (w[a] != 0) {
                const double fx = force[k] * scale, fy = force[k + padded] * scale, fz = force[k + 2 * padded] * scale;
                vv.x += omm::IC.dt * fx * w[a]; vv.y += omm::IC.dt * fy * w[a]; vv.z += omm::IC.dt * fz * w[a];
            }
            v0[a] = vv;
        }
    }
    if (C.water) omm::velocityConstraints<true, 3>(x0, v0, w);
    else if (C.nc == 1) omm::velocityConstraints<false, 1>(x0, v0, w);
    else if (C.nc == 2) omm::velocityConstraints<false, 2>(x0, v0, w);
    else if (C.nc == 3) omm::velocityConstraints<false, 3>(x0, v0, w);
    const double hdt = 0.5 * omm::IC.dt;
#pragma unroll
    for (int a = 0; a < 4; a++) {
        if (a >= C.na) continue;
        double3 p = x0[a], vv = v0[a];
        if (w[a] != 0) {
            p.x += vv.x * hdt; p.y += vv.y * hdt; p.z += vv.z * hdt;
            const double3 gn = omm::gauss3(omm::IC.seed, C.atom[a], st);
            const double b = sqrt(omm::IC.kT * (1 - omm::IC.a * omm::IC.a) * w[a]);
            vv.x = omm::IC.a * vv.x + b * gn.x; vv.y = omm::IC.a * vv.y + b * gn.y; vv.z = omm::IC.a * vv.z + b * gn.z;
            p.x += vv.x * hdt; p.y += vv.y * hdt; p.z += vv.z * hdt;
        }
        xp[a] = p; xu[a] = p; v0[a] = vv;
    }
    if (C.water) omm::settleLocal(C, x0, w, xp);
    else if (C.nc == 1) omm::shakeStar<1>(C, x0, w, xp);
    else if (C.nc == 2) omm::shakeStar<2>(C, x0, w, xp);
    else if (C.nc == 3) omm::shakeStar<3>(C, x0, w, xp);
#pragma unroll
    for (int a = 0; a < 4; a++) {
        if (a >= C.na) continue;
        const int k = k4[a];
        double3 vv = v0[a];
        vv.x += (xp[a].x - xu[a].x) * omm::IC.inv_dt; vv.y += (xp[a].y - xu[a].y) * omm::IC.inv_dt; vv.z += (xp[a].z - xu[a].z) * omm::IC.inv_dt;
        P p = posq[k];
        if (corr) {
            const float fx = (float)xp[a].x, fy = (float)xp[a].y, fz = (float)xp[a].z;
            p.x = fx; p.y = fy; p.z = fz;
            corr[k] = make_float4((float)(xp[a].x - fx), (float)(xp[a].y - fy), (float)(xp[a].z - fz), 0.f);
        } else { p.x = xp[a].x; p.y = xp[a].y; p.z = xp[a].z; }
        posq[k] = p;
        velm[k] = make_double4(vv.x, vv.y, vv.z, velm[k].w);
    }
}
// the kinetic energy from the half-step velocities (as OpenMM reports its LangevinMiddleIntegrator's)
__global__ void ommKinetic(int n, const double4* velm, double* ke) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    double e = 0;
    if (k < n) { const double4 v = velm[k]; if (v.w != 0) e = 0.5 * (v.x * v.x + v.y * v.y + v.z * v.z) / v.w; }
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(ke, e);
}

// ---- the kernel
class IntegrateOmmLangevinMiddleKernel : public KernelImpl {
public:
    static std::string Name() { return "IntegrateOmmLangevinMiddle"; }
    IntegrateOmmLangevinMiddleKernel(std::string name, const Platform& platform, CudaContext& cu) : KernelImpl(name, platform), cu(cu) {}
    ~IntegrateOmmLangevinMiddleKernel() { if (graph) cudaGraphExecDestroy(graph); }
    void initialize(const System& system, const OmmLangevinMiddleIntegrator& integ);
    void execute(ContextImpl& context, const OmmLangevinMiddleIntegrator& integ, int steps);
    double kineticEnergy();
private:
    void oneStep(ContextImpl& context, const OmmLangevinMiddleIntegrator& integ, cudaStream_t st, int offset);
    void relabel(cudaStream_t st) { ommInternal<<<(n + 255) / 256, 256, 0, st>>>(n, (const int*)cu.getAtomIndexArray().getDevicePointer(), internal); }
    CudaContext& cu;
    int n = 0, nunits = 0, warm = 0, K = 50; bool graphable = true;
    omm::Cluster* units = nullptr; double* invm = nullptr; int* internal = nullptr; unsigned long long* stepCount = nullptr; double* ke = nullptr;
    cudaGraphExec_t graph = nullptr; const void *gPos = nullptr, *gForce = nullptr; cudaStream_t gs = nullptr; ComputeQueue gq;
};

void IntegrateOmmLangevinMiddleKernel::initialize(const System& system, const OmmLangevinMiddleIntegrator& integ) {
    cu.getPlatformData().initializeContexts(system);   // (an integrator's kernel initialises the context's arrays: OpenMM's own do)
    cu.pushAsCurrent();
    if (cu.getUseDoublePrecision() == false && cu.getUseMixedPrecision() == false)
        throw OpenMMException("OmmLangevinMiddleIntegrator: mixed or double precision (its positions and velocities are double)");
    n = system.getNumParticles(); K = integ.getGraphSteps();
    if (K < 1) throw OpenMMException("OmmLangevinMiddleIntegrator: graphSteps must be at least 1");
    std::vector<double> mass(n), wv(n);
    for (int i = 0; i < n; i++) { mass[i] = system.getParticleMass(i); wv[i] = mass[i] == 0 ? 0 : 1 / mass[i]; }
    // constraint clusters (connected components of the constraint graph): waters (SETTLE) and stars (SHAKE), as omm-md's
    std::vector<int> parent(n); for (int i = 0; i < n; i++) parent[i] = i;
    std::function<int(int)> root = [&](int a) { while (parent[a] != a) a = parent[a] = parent[parent[a]]; return a; };
    const int nc = system.getNumConstraints();
    std::vector<int> ci(nc), cj(nc); std::vector<double> cd(nc);
    for (int k = 0; k < nc; k++) { system.getConstraintParameters(k, ci[k], cj[k], cd[k]); parent[root(ci[k])] = root(cj[k]); }
    std::vector<int> clusterOf(n, -1); std::vector<omm::Cluster> hc;
    for (int k = 0; k < nc; k++) {
        const int r = root(ci[k]);
        if (clusterOf[r] < 0) { clusterOf[r] = hc.size(); omm::Cluster C{}; hc.push_back(C); }
        omm::Cluster& C = hc[clusterOf[r]];
        auto local = [&](int a) { for (int t = 0; t < C.na; t++) if (C.atom[t] == a) return t;
                                  if (C.na == 4) throw OpenMMException("OmmLangevinMiddleIntegrator: a constraint cluster of more than 4 atoms (constraints HBonds make waters and X-H stars)");
                                  C.atom[C.na] = a; return C.na++; };
        if (C.nc == 3) throw OpenMMException("OmmLangevinMiddleIntegrator: a constraint cluster of more than 3 constraints");
        const int p = local(ci[k]), q = local(cj[k]);
        C.ca[C.nc] = p; C.cb[C.nc] = q; C.d2[C.nc] = cd[k] * cd[k]; C.nc++;
    }
    for (omm::Cluster& C : hc) {
        C.water = 0;
        if (C.na == 3 && C.nc == 3) {   // a water: an oxygen with two hydrogens of equal mass, two equal O-H lengths
            int o = -1; for (int t = 0; t < 3; t++) if (mass[C.atom[t]] > 10) o = t;
            double dOH = -1, dHH = -1; bool ok = o >= 0;
            for (int k = 0; k < 3 && ok; k++) {
                const double d = std::sqrt(C.d2[k]);
                if (C.ca[k] == o || C.cb[k] == o) { if (dOH < 0) dOH = d; else if (std::fabs(d - dOH) > 1e-9) ok = false; } else dHH = d;
            }
            const int h1 = (o + 1) % 3, h2 = (o + 2) % 3;
            if (ok && dHH > 0 && std::fabs(mass[C.atom[h1]] - mass[C.atom[h2]]) < 1e-9) {
                const int at[3] = {C.atom[o], C.atom[h1], C.atom[h2]};
                for (int k = 0; k < 3; k++) { auto rm = [&](int t) { return t == o ? 0 : (t == h1 ? 1 : 2); }; C.ca[k] = rm(C.ca[k]); C.cb[k] = rm(C.cb[k]); }
                C.atom[0] = at[0]; C.atom[1] = at[1]; C.atom[2] = at[2]; C.water = 1; C.dOH = dOH; C.dHH = dHH;
                continue;
            }
        }
        int centre = -1;   // a star: one atom in every constraint
        for (int t = 0; t < C.na && centre < 0; t++) { bool all = true; for (int k = 0; k < C.nc; k++) all &= (C.ca[k] == t || C.cb[k] == t); if (all) centre = t; }
        if (centre < 0 || C.na != C.nc + 1) throw OpenMMException("OmmLangevinMiddleIntegrator: a constraint cluster that is neither a water nor a star (it takes the shapes HBonds makes)");
        omm::Cluster S = C; int at[4]; float d2[3]; at[0] = C.atom[centre];
        for (int k = 0; k < C.nc; k++) { const int other = C.ca[k] == centre ? C.cb[k] : C.ca[k]; at[k + 1] = C.atom[other]; d2[k] = C.d2[k]; }
        for (int t = 0; t < C.na; t++) S.atom[t] = at[t];
        for (int k = 0; k < C.nc; k++) { S.ca[k] = 0; S.cb[k] = k + 1; S.d2[k] = d2[k]; }
        C = S;
    }
    std::vector<char> inCl(n, 0); for (auto& C : hc) for (int a = 0; a < C.na; a++) inCl[C.atom[a]] = 1;
    for (int i = 0; i < n; i++) if (!inCl[i]) { omm::Cluster U{}; U.atom[0] = i; U.na = 1; hc.push_back(U); }
    nunits = hc.size();
    CK(cudaMalloc(&units, nunits * sizeof(omm::Cluster))); CK(cudaMemcpy(units, hc.data(), nunits * sizeof(omm::Cluster), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&invm, n * 8)); CK(cudaMemcpy(invm, wv.data(), n * 8, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&internal, n * 4)); CK(cudaMalloc(&stepCount, 8)); CK(cudaMemset(stepCount, 0, 8)); CK(cudaMalloc(&ke, 8));
    CK(cudaStreamCreate(&gs)); gq = std::make_shared<CudaQueue>((CUstream)gs);
    omm::IntegratorConsts ic{};
    const double dt = integ.getStepSize(), kB = 0.00831446261815324;
    ic.dt = dt; ic.inv_dt = 1 / dt; ic.a = std::exp(-integ.getFriction() * dt); ic.kT = kB * integ.getTemperature();
    ic.seed = integ.getRandomNumberSeed() ? integ.getRandomNumberSeed() : 12345u; ic.tol = (float)integ.getConstraintTolerance();
    Vec3 a, b, c; system.getDefaultPeriodicBoxVectors(a, b, c);
    ic.L[0] = a[0]; ic.L[1] = b[1]; ic.L[2] = c[2]; for (int k = 0; k < 3; k++) ic.invL[k] = 1 / ic.L[k];   // (wrapd: a cluster split by the box)
    CK(cudaMemcpyToSymbol(omm::IC, &ic, sizeof ic));
    // a run of steps can be one graph only if every force evaluates on the device alone: a barostat decides on the host
    for (int i = 0; i < system.getNumForces(); i++) {
        const std::string t = system.getForce(i).getName();
        if (t.find("Barostat") != std::string::npos) graphable = false;
    }
    cu.popAsCurrent();
}

void IntegrateOmmLangevinMiddleKernel::oneStep(ContextImpl& context, const OmmLangevinMiddleIntegrator& integ, cudaStream_t st, int offset) {
    context.calcForcesAndEnergy(true, false, integ.getIntegrationForceGroups());
    if (ommJoinPending) { CK(cudaStreamWaitEvent(st, ommForceDone, 0)); ommJoinPending = false; }   // (omm's force, beside OpenMM's: OmmForce.cu)
    const long long* force = (const long long*)cu.getLongForceBuffer().getDevicePointer();
    double4* velm = (double4*)cu.getVelm().getDevicePointer();
    if (cu.getUseDoublePrecision())
        ommIntegrate<double4><<<(nunits + 63) / 64, 64, 0, st>>>(nunits, units, internal, (double4*)cu.getPosq().getDevicePointer(), nullptr, velm, force, cu.getPaddedNumAtoms(), invm, stepCount, offset);
    else
        ommIntegrate<float4><<<(nunits + 63) / 64, 64, 0, st>>>(nunits, units, internal, (float4*)cu.getPosq().getDevicePointer(), (float4*)cu.getPosqCorrection().getDevicePointer(), velm, force, cu.getPaddedNumAtoms(), invm, stepCount, offset);
}

void IntegrateOmmLangevinMiddleKernel::execute(ContextImpl& context, const OmmLangevinMiddleIntegrator& integ, int steps) {
    cu.pushAsCurrent();
    cudaStream_t st = (cudaStream_t)cu.getCurrentStream();
    const double dt = integ.getStepSize();
    relabel(st);   // (positions set, or the atoms reordered, since the last call)
    while (steps > 0) {
        const void* pos = (const void*)cu.getPosq().getDevicePointer(); const void* frc = (const void*)cu.getLongForceBuffer().getDevicePointer();
        if (graph && (pos != gPos || frc != gForce)) { CK(cudaGraphExecDestroy(graph)); graph = nullptr; }
        if (graphable && warm >= 2 && steps >= K) {
            if (!graph) {
                // K steps, OpenMM's force evaluation with them, captured from OpenMM's stream; a force that synchronises or
                // reads back on the host breaks the capture, and the steps are then taken one at a time from here on
                cudaGraph_t g = nullptr; bool ok = true;
                // (OpenMM works on the legacy default stream, which cannot be captured: its current queue is pointed at
                // our stream - blocking, so ordered with the default stream's work - for the capture, and the graph runs there)
                cu.setCurrentQueue(gq);
                CK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeRelaxed));
                ommDynamicsOnly = true;   // (omm's force leaves out what the constraints take: OmmForce.cu)
                try { for (int s = 0; s < K; s++) oneStep(context, integ, gs, s); ommAdvance<<<1, 1, 0, gs>>>(stepCount, K); } catch (std::exception& ex) { ok = false; fprintf(stderr, "OmmLangevinMiddleIntegrator: capturing a step: %s\n", ex.what()); }
                ommDynamicsOnly = false; ommJoinPending = false;
                const cudaError_t e = cudaStreamEndCapture(gs, &g);
                cu.restoreDefaultQueue();
                if (!ok || e != cudaSuccess || cudaGraphInstantiate(&graph, g, cudaGraphInstantiateFlagUseNodePriority) != cudaSuccess) {
                    cudaGetLastError(); if (g) cudaGraphDestroy(g); graph = nullptr; graphable = false;
                    fprintf(stderr, "OmmLangevinMiddleIntegrator: a force cannot be captured into a graph; stepping one at a time\n");
                    continue;
                }
                CK(cudaGraphDestroy(g)); gPos = pos; gForce = frc;
            }
            CK(cudaGraphLaunch(graph, gs));
            context.setTime(context.getTime() + K * dt); context.setStepCount(context.getStepCount() + K); steps -= K;
        } else {
            oneStep(context, integ, st, 0); ommAdvance<<<1, 1, 0, st>>>(stepCount, 1);
            context.setTime(context.getTime() + dt); context.setStepCount(context.getStepCount() + 1); steps--; warm++;
        }
        cu.reorderAtoms(); if (cu.getAtomsWereReordered()) relabel(st);
        if (cu.getAtomsWereReordered()) warm = 0;   // (a step taken directly next, so the force sees the reordering)
    }
    cu.popAsCurrent();
}

double IntegrateOmmLangevinMiddleKernel::kineticEnergy() {
    cu.pushAsCurrent();
    cudaStream_t st = (cudaStream_t)cu.getCurrentStream();
    CK(cudaMemsetAsync(ke, 0, 8, st));
    ommKinetic<<<(n + 255) / 256, 256, 0, st>>>(n, (const double4*)cu.getVelm().getDevicePointer(), ke);
    double e; CK(cudaMemcpyAsync(&e, ke, 8, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
    cu.popAsCurrent();
    return e;
}

// ---- the integrator
OmmLangevinMiddleIntegrator::OmmLangevinMiddleIntegrator(double T, double gamma, double dt, int k) : temperature(T), friction(gamma), graphSteps(k) {
    setStepSize(dt); setConstraintTolerance(1e-5);
}
void OmmLangevinMiddleIntegrator::initialize(ContextImpl& c) {
    context = &c; owner = &c.getOwner();
    kernel = c.getPlatform().createKernel(IntegrateOmmLangevinMiddleKernel::Name(), c);
    kernel.getAs<IntegrateOmmLangevinMiddleKernel>().initialize(c.getSystem(), *this);
}
void OmmLangevinMiddleIntegrator::cleanup() { kernel = Kernel(); }
std::vector<std::string> OmmLangevinMiddleIntegrator::getKernelNames() { return {IntegrateOmmLangevinMiddleKernel::Name()}; }
void OmmLangevinMiddleIntegrator::step(int steps) {
    if (context == nullptr) throw OpenMMException("OmmLangevinMiddleIntegrator: not bound to a context");
    kernel.getAs<IntegrateOmmLangevinMiddleKernel>().execute(*context, *this, steps);
}
double OmmLangevinMiddleIntegrator::computeKineticEnergy() { return kernel.getAs<IntegrateOmmLangevinMiddleKernel>().kineticEnergy(); }

class OmmLangevinMiddleIntegratorProxy : public SerializationProxy {
public:
    OmmLangevinMiddleIntegratorProxy() : SerializationProxy("OmmLangevinMiddleIntegrator") {}
    void serialize(const void* object, SerializationNode& node) const override {
        const OmmLangevinMiddleIntegrator& i = *static_cast<const OmmLangevinMiddleIntegrator*>(object);
        node.setIntProperty("version", 1).setDoubleProperty("stepSize", i.getStepSize()).setDoubleProperty("constraintTolerance", i.getConstraintTolerance())
            .setDoubleProperty("temperature", i.temperature).setDoubleProperty("friction", i.friction).setIntProperty("randomSeed", i.seed)
            .setIntProperty("graphSteps", i.graphSteps).setIntProperty("integrationForceGroups", i.getIntegrationForceGroups());
    }
    void* deserialize(const SerializationNode& node) const override {
        auto* i = new OmmLangevinMiddleIntegrator(node.getDoubleProperty("temperature"), node.getDoubleProperty("friction"),
                                                  node.getDoubleProperty("stepSize"), node.getIntProperty("graphSteps", 50));
        i->setConstraintTolerance(node.getDoubleProperty("constraintTolerance", 1e-5)); i->seed = node.getIntProperty("randomSeed", 0);
        i->setIntegrationForceGroups(node.getIntProperty("integrationForceGroups", -1));
        return i;
    }
};

KernelImpl* createIntegrator(std::string name, const Platform& platform, CudaContext& cu) { return new IntegrateOmmLangevinMiddleKernel(name, platform, cu); }

}  // namespace OmmPlugin
