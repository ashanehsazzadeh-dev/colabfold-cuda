"""Stock OpenMM vs cuPotential on OpenMM's benchmark systems.

  run omm/bench_openmm.py --system=dhfr|apoa1 --arm=stock|cupo|cupo-pme|cupo-stock|omm --check     force error vs a tight PME reference
  run omm/bench_openmm.py --system=dhfr --arm=stock --steps=5000                      ns/day, NVT, 2 fs, HBonds, mixed
  run omm/bench_openmm.py --system=stmv --amber-suite=<dir> --hmass=1.5 --dt=4 ...    OpenMM benchmark.py's protocol
(the systems: tools/systems.py)
"""
import argparse, time, sys, os
import numpy as np
import openmm as mm, openmm.app as app, openmm.unit as u

ap = argparse.ArgumentParser()
ap.add_argument('--system', default='dhfr'); ap.add_argument('--arm', default='stock')
ap.add_argument('--steps', type=int, default=0); ap.add_argument('--warm', type=int, default=200, help="steps before the timed ones (omm's integrator times its list settings in its first graphs: a second or two of steps)"); ap.add_argument('--check', action='store_true')
ap.add_argument('--npt', action='store_true'); ap.add_argument('--profile', action='store_true'); ap.add_argument('--cutoff', type=float, default=0.9)
ap.add_argument('--dt', type=float, default=2.0, help='fs'); ap.add_argument('--hmass', type=float, default=None, help='hydrogen mass, amu')
ap.add_argument('--amber-suite', default=None)
ap.add_argument('--tolerance', type=float, default=5e-4, help="the NonbondedForce's Ewald error tolerance (stock's PME and omm's both take it)")
ap.add_argument('--barostat', default='device', help="omm+int with --npt: the barostat's moves on the device ('device') or OpenMM's own ('openmm')")
ap.add_argument('--equil', type=int, default=10000, help="omm+int: steps before the warm ones, after which the list's settings are timed again (a start still settling times another pace's)")
ap.add_argument('--no-tune-list', action='store_true', help="omm+int: the force's own list settings, not those timed in the run's first graphs")
ap.add_argument('--no-native-loop', action='store_true', help="omm+int: the step on OpenMM's arrays, not omm-md's loop in the graphs")
ap.add_argument('--omm-list', default=None, help="the omm arms' list settings skin,skin_h,overflow (default: chosen from the system's size)")
ap.add_argument('--ref-tolerance', type=float, default=1e-6, help="--check's reference PME tolerance (1e-5 on Cellulose, 3e-5 on STMV: OpenMM in double breaks below)")
a = ap.parse_args()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tools'))
import systems
_, POS, _ = systems.make(a.system, a.cutoff, 5e-4, a.hmass, a.amber_suite)

def make(tol):
    s = systems.make(a.system, a.cutoff, tol, a.hmass, a.amber_suite)[0]
    for f in s.getForces():
        if isinstance(f, mm.NonbondedForce): f.setUseDispersionCorrection(True)
    if a.npt: s.addForce(mm.MonteCarloBarostat(1*u.bar, 300*u.kelvin))
    return s

def arm(s, name):
    # stock: OpenMM's own; omm: omm's plugin for the NonbondedForce (omm/openmm), OpenMM's integrator and barostat;
    # cupo: cuPotential's force with its own integrator and barostat; cupo-pme: the same with its PME splitting;
    # cupo-stock: cuPotential's PME force, OpenMM's integrator
    stockInteg = lambda: mm.LangevinMiddleIntegrator(300*u.kelvin, 1/u.picosecond, a.dt*1e-3*u.picoseconds)
    if name == 'stock':
        return s, stockInteg()
    if name in ('omm', 'omm+int'):
        # omm: the plugin's force, OpenMM's integrator; omm+int: and omm's integrator (runs of steps as CUDA graphs)
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'openmm')); import omm_openmm
        i, src = [(i, f) for i, f in enumerate(s.getForces()) if isinstance(f, mm.NonbondedForce)][0]
        kw = dict(zip(('skin', 'skin_h', 'overflow'), (float(a.omm_list.split(',')[0]), float(a.omm_list.split(',')[1]), int(a.omm_list.split(',')[2])))) if a.omm_list else {}
        s.addForce(omm_openmm.NonbondedForce(src, **kw)); s.removeForce(i)
        if name == 'omm+int': return s, omm_openmm.LangevinMiddleIntegrator(300, 1, a.dt * 1e-3, barostat=a.barostat, native_loop=not a.no_native_loop, tune_list=not a.no_tune_list)
        return s, stockInteg()
    import nv_openmm_plugin as nv
    i, src = [(i, f) for i, f in enumerate(s.getForces()) if isinstance(f, mm.NonbondedForce)][0]
    src.setPMEParameters(0, 0, 0, 0)
    # (cupo: its default Prolate splitting; cupo-pme: its PME, OpenMM's own numerics, with its integrator; cupo-stock: PME, OpenMM's integrator)
    f = nv.NonbondedForce(src) if name == 'cupo' else nv.NonbondedForce(src, nv.NonbondedForce.AutoBoxSafety, nv.NonbondedForce.PME)
    f.setForceGroup(src.getForceGroup())
    s.addForce(f); s.removeForce(i)
    if name == 'cupo-stock': return s, stockInteg()
    if a.npt:
        j = [k for k, g in enumerate(s.getForces()) if isinstance(g, mm.MonteCarloBarostat)][0]
        s.removeForce(j); s.addForce(nv.MonteCarloBarostat(1*u.bar, 300*u.kelvin))
    return s, nv.LangevinMiddleIntegrator(300*u.kelvin, 1/u.picosecond, a.dt*1e-3*u.picoseconds)

CUDA = mm.Platform.getPlatformByName('CUDA')
def ctx(s, integ, prec='mixed'):
    c = mm.Context(s, integ, CUDA, {'Precision': prec}); c.setPositions(POS); return c

def forces(c):
    st = c.getState(getForces=True, getEnergy=True)
    return st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole/u.nanometer), st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

REFTOL = a.ref_tolerance   # 1e-7 in double returns ~1e31 kJ/mol on ApoA1 (an OpenMM quirk, not ours)
name = a.arm
s, integ = arm(make(a.tolerance), name)
c = ctx(s, integ)
print(f'{a.system} {name}: {s.getNumParticles()} atoms, cutoff {a.cutoff} nm', flush=True)
if a.check:
    ref = ctx(make(REFTOL), mm.VerletIntegrator(0.001), 'double')
    fr, er = forces(ref); f, e = forces(c)
    rel = np.sqrt(((f-fr)**2).sum()/(fr**2).sum())
    print(f'  energy {e:.2f} vs ref {er:.2f} kJ/mol (diff {e-er:+.2f}); force rel RMS error {rel:.2e}')
if a.steps:
    c.setVelocitiesToTemperature(300 * u.kelvin, 1)   # (as OpenMM's benchmark.py: from rest the first picoseconds relist less, and omm's integrator's first list timings - the force's own choice - read fast)
    if name == 'omm+int':   # (the list's settings timed once the start has settled, and the timed steps after they are chosen)
        import omm_openmm
        if not a.no_tune_list and a.equil: integ.step(a.equil); omm_openmm.tune_list(c)
        integ.step(1000)
        while not omm_openmm.list_tuned(c): integ.step(1000)
    integ.step(a.warm)   # warm (graph capture)
    c.getState(getEnergy=True)
    if a.profile:   # nsys --capture-range=cudaProfilerApi: the timed steps only, not setup or autotuning
        import ctypes; rt = ctypes.CDLL('libcudart.so.13'); rt.cudaProfilerStart()
    t = time.perf_counter(); integ.step(a.steps); c.getState(getEnergy=True); dt = time.perf_counter() - t
    if a.profile: rt.cudaProfilerStop()
    print(f'  {a.steps} steps {dt:.2f} s  ->  {a.steps*a.dt*1e-6/dt*86400:.1f} ns/day')
    if name == 'omm+int': import omm_openmm; on, why = omm_openmm.native_loop(c); print("  omm-md's loop in the graphs" if on else f'  the step on OpenMM\'s arrays ({why})')
