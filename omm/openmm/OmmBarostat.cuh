// OmmApplyMonteCarloBarostatKernel: OpenMM's barostat kernel (CommonApplyMonteCarloBarostatKernel - its saved and restored
// state, its kinetic energy) with the one step that dominates a move replaced: scaling each molecule's centre. OpenMM's
// scalePositions takes a thread a molecule and walks its atoms serially, twice - so a protein's chain is one thread over
// thousands of atoms (540 us of a DHFR move on an A100, more than the 25 steps between moves). Here: every atom adds its
// position to its molecule's centre (double atomics), then every atom moves by its centre times (scale - 1) - OpenMM's
// arithmetic (the geometric centre, posq alone moved: mixed precision's correction kept), in parallel. Given to the
// contexts whose System has an OmmNonbondedForce (OmmForce.cu's factory); the others get OpenMM's own.
#include "openmm/common/CommonKernels.h"

namespace OmmPlugin {

template <typename P>
__global__ void ommBaroCentres(int n, const P* __restrict__ posq, const int* __restrict__ atomIndex, const int* __restrict__ molOf, double* centre) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= n) return;
    const int m = molOf[atomIndex[k]]; const P p = posq[k];
    atomicAdd(&centre[3 * m], (double)p.x); atomicAdd(&centre[3 * m + 1], (double)p.y); atomicAdd(&centre[3 * m + 2], (double)p.z);
}
template <typename P>
__global__ void ommBaroScale(int n, P* posq, const int* __restrict__ atomIndex, const int* __restrict__ molOf, const double* __restrict__ centre,
                             const double* __restrict__ invCount, double sx, double sy, double sz) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= n) return;
    const int m = molOf[atomIndex[k]]; const double w = invCount[m];
    P p = posq[k];
    p.x += centre[3 * m] * w * (sx - 1); p.y += centre[3 * m + 1] * w * (sy - 1); p.z += centre[3 * m + 2] * w * (sz - 1);
    posq[k] = p;
}

class OmmApplyMonteCarloBarostatKernel : public CommonApplyMonteCarloBarostatKernel {
public:
    OmmApplyMonteCarloBarostatKernel(std::string name, const Platform& platform, CudaContext& cu) : CommonApplyMonteCarloBarostatKernel(name, platform, cu), cu(cu) {}
    ~OmmApplyMonteCarloBarostatKernel() { for (void* p : {(void*)molOf, (void*)centre, (void*)invCount, savedForce}) if (p) cudaFree(p); }
    void initialize(const System& system, const Force& barostat, int components, bool rigidMolecules) override {
        CommonApplyMonteCarloBarostatKernel::initialize(system, barostat, components, rigidMolecules);
        rigid = rigidMolecules; comps = components;
    }
    // (the forces saved and put back beside the coordinates: OmmShared, OmmForce.cu)
    void saveCoordinates(ContextImpl& context) override {
        CommonApplyMonteCarloBarostatKernel::saveCoordinates(context);
        cu.setAsCurrent();
        const size_t bytes = 3 * (size_t)cu.getPaddedNumAtoms() * sizeof(long long);
        if (bytes != savedBytes) { if (savedForce) CK(cudaFree(savedForce)); CK(cudaMalloc(&savedForce, bytes)); savedBytes = bytes; }
        CK(cudaMemcpyAsync(savedForce, (const void*)cu.getLongForceBuffer().getDevicePointer(), bytes, cudaMemcpyDeviceToDevice, (cudaStream_t)cu.getCurrentStream()));
        OmmShared& sh = ommSharedOf(cu); sh.baroForcesOk = sh.evalsSinceStep > 0;
    }
    void restoreCoordinates(ContextImpl& context) override {
        CommonApplyMonteCarloBarostatKernel::restoreCoordinates(context);
        cu.setAsCurrent();
        if (savedForce) CK(cudaMemcpyAsync((void*)cu.getLongForceBuffer().getDevicePointer(), savedForce, savedBytes, cudaMemcpyDeviceToDevice, (cudaStream_t)cu.getCurrentStream()));
        ommSharedOf(cu).baroRejected = true;
    }
    void scaleCoordinates(ContextImpl& context, double sx, double sy, double sz) override {
        { OmmShared& sh = ommSharedOf(cu); sh.baroMoved = true; sh.baroRejected = false; }
        // (the first call through OpenMM's own at scale 1 - a no-op move that sets up what its other methods share - and
        // a barostat that also shears the box, OpenMM's throughout)
        if (!molOf || comps == 6) { CommonApplyMonteCarloBarostatKernel::scaleCoordinates(context, comps == 6 ? sx : 1, comps == 6 ? sy : 1, comps == 6 ? sz : 1); if (comps == 6) return; setup(context); }
        cu.setAsCurrent();
        cudaStream_t st = (cudaStream_t)cu.getCurrentStream();
        const int* atomIndex = (const int*)cu.getAtomIndexArray().getDevicePointer();
        const int G = (n + 255) / 256;
        CK(cudaMemsetAsync(centre, 0, 3 * nm * sizeof(double), st));
        if (cu.getUseDoublePrecision()) {
            double4* p = (double4*)cu.getPosq().getDevicePointer();
            ommBaroCentres<double4><<<G, 256, 0, st>>>(n, p, atomIndex, molOf, centre); ommBaroScale<double4><<<G, 256, 0, st>>>(n, p, atomIndex, molOf, centre, invCount, sx, sy, sz);
        } else {
            float4* p = (float4*)cu.getPosq().getDevicePointer();
            ommBaroCentres<float4><<<G, 256, 0, st>>>(n, p, atomIndex, molOf, centre); ommBaroScale<float4><<<G, 256, 0, st>>>(n, p, atomIndex, molOf, centre, invCount, sx, sy, sz);
        }
        CK(cudaGetLastError());
    }
private:
    void setup(ContextImpl& context) {   // each atom's molecule (OpenMM's, or the atom itself when molecules are not kept rigid)
        n = context.getSystem().getNumParticles();
        std::vector<int> mo(n); std::vector<double> ic;
        if (rigid) { const auto& mols = context.getMolecules(); for (size_t m = 0; m < mols.size(); m++) { for (int a : mols[m]) mo[a] = m; ic.push_back(1.0 / mols[m].size()); } }
        else { for (int a = 0; a < n; a++) mo[a] = a; ic.assign(n, 1.0); }
        nm = ic.size();
        CK(cudaMalloc(&molOf, n * sizeof(int))); CK(cudaMalloc(&centre, 3 * nm * sizeof(double))); CK(cudaMalloc(&invCount, nm * sizeof(double)));
        CK(cudaMemcpy(molOf, mo.data(), n * sizeof(int), cudaMemcpyHostToDevice)); CK(cudaMemcpy(invCount, ic.data(), nm * sizeof(double), cudaMemcpyHostToDevice));
    }
    CudaContext& cu; bool rigid = true; int comps = 1, n = 0, nm = 0;
    int* molOf = nullptr; double *centre = nullptr, *invCount = nullptr; void* savedForce = nullptr; size_t savedBytes = 0;
};

}  // namespace OmmPlugin
