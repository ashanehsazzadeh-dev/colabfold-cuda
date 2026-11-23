// omm's LangevinMiddle integrator for OpenMM: the same scheme as OpenMM's LangevinMiddleIntegrator (BAOAB-like, the
// thermostat in the middle, half-step velocities), its update fused into one kernel a constraint cluster (waters by
// SETTLE, X-H stars by SHAKE: the shapes HBonds gives), and whole runs of steps - OpenMM's force evaluation with them -
// replayed as one CUDA graph when every force in the system can be captured (no barostat: a barostat's moves are host
// decisions, and with one the steps are taken one at a time).
#pragma once
#include "openmm/Integrator.h"
#include "openmm/Kernel.h"

namespace OmmPlugin {

class OmmLangevinMiddleIntegrator : public OpenMM::Integrator {
public:
    OmmLangevinMiddleIntegrator(double temperature, double friction, double stepSize, int graphSteps = 50);
    double getTemperature() const { return temperature; }
    double getFriction() const { return friction; }
    int getRandomNumberSeed() const { return seed; }
    void setRandomNumberSeed(int s) { seed = s; }
    int getGraphSteps() const { return graphSteps; }
    void step(int steps) override;
    double getVelocityTimeOffset() const override { return getStepSize() / 2; }
    double temperature, friction; int seed = 0, graphSteps = 50;
    // what changed in the context since the last step() (set by OpenMM through stateChanged, read by the kernel)
    mutable bool positionsChanged = false, parametersChanged = false;
    void stateChanged(OpenMM::State::DataType changed) override {
        if (changed == OpenMM::State::Positions) positionsChanged = true;
        if (changed == OpenMM::State::Parameters || changed == OpenMM::State::ParameterDerivatives) parametersChanged = true;
    }
protected:
    void initialize(OpenMM::ContextImpl& context) override;
    void cleanup() override;
    std::vector<std::string> getKernelNames() override;
    double computeKineticEnergy() override;
    bool kineticEnergyRequiresForce() const override { return false; }
private:
    OpenMM::Kernel kernel;
};

}  // namespace OmmPlugin
