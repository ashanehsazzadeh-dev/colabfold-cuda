"""OmmNonbondedForce against OpenMM's NonbondedForce, setting by setting: what a NonbondedForce can be asked for, omm
asked the same - forces and energy against OpenMM's PME at 1e-6 in double precision with that setting, the bar each
case's own (omm's accuracy, ~3e-4 relative at the default tolerance; the energy within a few kJ/mol of a 3e5 total).
  run omm/openmm/test_parity.py [--system=dhfr] [--only=name,...]
Each case prints ok or FAIL with its numbers; the exit status is the number of failures."""
import argparse, os, sys
import numpy as np
import openmm as mm, openmm.unit as u
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); sys.path.insert(0, os.path.join(here, '..', 'tools'))
import omm_openmm, systems
ap = argparse.ArgumentParser(); ap.add_argument('--system', default='dhfr'); ap.add_argument('--only', default='')
a = ap.parse_args()
CUDA = mm.Platform.getPlatformByName('CUDA')
fails = []
def report(name, ok, msg):
    print(f'{name:<22} {"ok  " if ok else "FAIL"} {msg}', flush=True)
    if not ok: fails.append(name)
def want(name): return not a.only or name in a.only.split(',')

S0, POS, _ = systems.make(a.system, 0.9, 5e-4, None, None)
def nbOf(s): return next((i, f) for i, f in enumerate(s.getForces()) if isinstance(f, mm.NonbondedForce))

def state(s, prec, pos=POS):
    c = mm.Context(s, mm.VerletIntegrator(0.001), CUDA, {'Precision': prec}); c.setPositions(pos)
    st = c.getState(getForces=True, getEnergy=True); del c
    return st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer), st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

def compare(name, change, frel=5e-4, ediff=5.0):
    """the system with its NonbondedForce changed by change(nbf): stock OpenMM (PME 1e-6, double) against omm (mixed)"""
    ref = mm.XmlSerializer.clone(S0); i, nb = nbOf(ref); change(nb); nb.setEwaldErrorTolerance(1e-6)
    om = mm.XmlSerializer.clone(S0); j, nb2 = nbOf(om); change(nb2)
    om.addForce(omm_openmm.NonbondedForce(nb2)); om.removeForce(j)
    Fr, Er = state(ref, 'double'); F, E = state(om, 'mixed')
    rel = np.linalg.norm(F - Fr) / np.linalg.norm(Fr)
    report(name, rel < frel and abs(E - Er) < ediff, f'forces rel RMS {rel:.2e}, energy {E:.2f} against {Er:.2f} (diff {E - Er:+.2f})')
    return rel, E - Er

if want('default'):
    compare('default', lambda nb: None)

if want('switching'):
    # OpenMM's LJ switching function (CHARMM's force fields: 1.0-1.2 nm; here 0.75 and 0.85 against the 0.9 cutoff), with
    # and without the dispersion correction (which OpenMM integrates through the switch)
    def sw(d, disp):
        def f(nb): nb.setUseSwitchingFunction(True); nb.setSwitchingDistance(d); nb.setUseDispersionCorrection(disp)
        return f
    for d in (0.75, 0.85):
        for disp in (False, True): compare(f'switching {d}{" +disp" if disp else ""}', sw(d, disp))
    # (and the switch's size against omm without one: what the comparison would miss if the switch did nothing)
    i, nb = nbOf(mm.XmlSerializer.clone(S0))
    off = mm.XmlSerializer.clone(S0); _, n1 = nbOf(off); n1.setEwaldErrorTolerance(1e-6)
    on = mm.XmlSerializer.clone(S0); _, n2 = nbOf(on); n2.setEwaldErrorTolerance(1e-6); n2.setUseSwitchingFunction(True); n2.setSwitchingDistance(0.75)
    F1, E1 = state(off, 'double'); F2, E2 = state(on, 'double')
    print(f'{"":<22}      (the switch at 0.75 itself: forces {np.linalg.norm(F2 - F1) / np.linalg.norm(F1):.2e} relative, energy {E2 - E1:+.1f} kJ/mol)')

if want('serialize'):
    # a switched omm force through XML and back: the same forces
    om = mm.XmlSerializer.clone(S0); j, nb2 = nbOf(om); nb2.setUseSwitchingFunction(True); nb2.setSwitchingDistance(0.8)
    om.addForce(omm_openmm.NonbondedForce(nb2)); om.removeForce(j)
    F1, E1 = state(om, 'mixed'); F2, E2 = state(mm.XmlSerializer.clone(om), 'mixed')
    report('serialize', np.abs(F1 - F2).max() < 1e-3 and abs(E1 - E2) < 1e-3, f'through XML and back: forces {np.abs(F1 - F2).max():.1e}, energy {E1 - E2:+.1e}')

print(f'{len(fails)} failed' + (': ' + ', '.join(fails) if fails else ''))
sys.exit(len(fails))
