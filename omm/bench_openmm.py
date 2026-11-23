"""Stock OpenMM vs cuPotential on OpenMM's benchmark systems.

  run omm/bench_openmm.py --system=dhfr|apoa1 --arm=stock|cupo|cupo-pme --check     force error vs a tight PME reference
  run omm/bench_openmm.py --system=dhfr --arm=stock --steps=5000                      ns/day, NVT, 2 fs, HBonds, mixed
"""
import argparse, time, sys, os
import numpy as np
import openmm as mm, openmm.app as app, openmm.unit as u

ap = argparse.ArgumentParser()
ap.add_argument('--system', default='dhfr'); ap.add_argument('--arm', default='stock')
ap.add_argument('--steps', type=int, default=0); ap.add_argument('--check', action='store_true')
ap.add_argument('--npt', action='store_true'); ap.add_argument('--profile', action='store_true'); ap.add_argument('--cutoff', type=float, default=0.9)
a = ap.parse_args()

D = os.path.join(sys.prefix, 'share/openmm/examples/benchmarks')
pdb = app.PDBFile(os.path.join(D, {'dhfr': '5dfr_solv-cube_equil.pdb', 'apoa1': 'apoa1.pdb'}[a.system]))
ff = app.ForceField('amber14-all.xml', 'amber14/tip3p.xml')

def make(tol):
    s = ff.createSystem(pdb.topology, nonbondedMethod=app.PME, nonbondedCutoff=a.cutoff*u.nanometer,
                        constraints=app.HBonds, ewaldErrorTolerance=tol)
    for f in s.getForces():
        if isinstance(f, mm.NonbondedForce): f.setUseDispersionCorrection(True)
    if a.npt: s.addForce(mm.MonteCarloBarostat(1*u.bar, 300*u.kelvin))
    return s

def arm(s, name):
    if name == 'stock':
        return s, mm.LangevinMiddleIntegrator(300*u.kelvin, 1/u.picosecond, 0.002*u.picoseconds)
    import nv_openmm_plugin as nv
    i, src = [(i, f) for i, f in enumerate(s.getForces()) if isinstance(f, mm.NonbondedForce)][0]
    src.setPMEParameters(0, 0, 0, 0)
    f = nv.NonbondedForce(src) if name == 'cupo' else nv.NonbondedForce(src, nv.NonbondedForce.AutoBoxSafety, nv.NonbondedForce.PME)
    f.setForceGroup(src.getForceGroup())
    s.addForce(f); s.removeForce(i)
    if a.npt:
        j = [k for k, g in enumerate(s.getForces()) if isinstance(g, mm.MonteCarloBarostat)][0]
        s.removeForce(j); s.addForce(nv.MonteCarloBarostat(1*u.bar, 300*u.kelvin))
    return s, nv.LangevinMiddleIntegrator(300*u.kelvin, 1/u.picosecond, 0.002*u.picoseconds)

CUDA = mm.Platform.getPlatformByName('CUDA')
def ctx(s, integ, prec='mixed'):
    c = mm.Context(s, integ, CUDA, {'Precision': prec}); c.setPositions(pdb.positions); return c

def forces(c):
    st = c.getState(getForces=True, getEnergy=True)
    return st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole/u.nanometer), st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

REFTOL = 1e-6   # 1e-7 in double returns ~1e31 kJ/mol on ApoA1 (an OpenMM quirk, not ours)
name = a.arm
s, integ = arm(make(5e-4), name)
c = ctx(s, integ)
print(f'{a.system} {name}: {s.getNumParticles()} atoms, cutoff {a.cutoff} nm', flush=True)
if a.check:
    ref = ctx(make(REFTOL), mm.VerletIntegrator(0.001), 'double')
    fr, er = forces(ref); f, e = forces(c)
    rel = np.sqrt(((f-fr)**2).sum()/(fr**2).sum())
    print(f'  energy {e:.2f} vs ref {er:.2f} kJ/mol (diff {e-er:+.2f}); force rel RMS error {rel:.2e}')
if a.steps:
    integ.step(200)   # warm (graph capture, tuning)
    c.getState(getEnergy=True)
    if a.profile:   # nsys --capture-range=cudaProfilerApi: the timed steps only, not setup or autotuning
        import ctypes; rt = ctypes.CDLL('libcudart.so.13'); rt.cudaProfilerStart()
    t = time.perf_counter(); integ.step(a.steps); c.getState(getEnergy=True); dt = time.perf_counter() - t
    if a.profile: rt.cudaProfilerStop()
    print(f'  {a.steps} steps {dt:.2f} s  ->  {a.steps*0.002e-3/dt*86400:.1f} ns/day')
