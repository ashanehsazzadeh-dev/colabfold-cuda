// omm as an OpenMM force: OmmNonbondedForce stands in for a NonbondedForce (PME, rectangular box) on the CUDA platform,
// computing the same physics with omm's ESP electrostatics and pair list (omm/src). Made from a NonbondedForce - in Python
// with omm_openmm.NonbondedForce(force), which goes through OpenMM's XmlSerializer and needs no wrapper build.
#pragma once
#include "openmm/Force.h"
#include "openmm/NonbondedForce.h"
#include <vector>

namespace OmmPlugin {

class OmmNonbondedForce : public OpenMM::Force {
public:
    OmmNonbondedForce() {}
    explicit OmmNonbondedForce(const OpenMM::NonbondedForce& src);
    OpenMM::NonbondedForce toNonbondedForce() const;     // the same parameters as a NonbondedForce (serialization)
    bool usesPeriodicBoundaryConditions() const override { return true; }
    // the list's skins (nm; heavy atoms, hydrogens) and the overflow cap (atoms a step past their half skin computed
    // directly before the list is rebuilt); negative: chosen from the system's size
    double skin = -1, skinH = -1; int overflowCap = -1;
    // the parameters (as NonbondedForce holds them)
    double cutoff = 1.0, ewaldTolerance = 5e-4; bool dispersionCorrection = true; int method = OpenMM::NonbondedForce::PME;
    bool useSwitching = false; double switchingDistance = -1;   // (OpenMM's LJ switching function)
    std::vector<double> q, sig, eps;
    std::vector<int> ei, ej; std::vector<double> eqq, esig, eeps;
protected:
    OpenMM::ForceImpl* createImpl() const override;
};

}  // namespace OmmPlugin
