"""The benchmark systems, built the same way for omm's exporter and for the OpenMM / cuPotential harness.

  dhfr, apoa1          OpenMM's own benchmark PDBs (share/openmm/examples/benchmarks) with amber14 + TIP3P
  jac, cellulose, stmv the Amber20 benchmark suite's PME systems (https://ambermd.org/Amber20_Benchmark_Suite.tar.gz:
                       PME/Topologies/<name>.prmtop, PME/Coordinates/<name>.inpcrd under --amber-suite), as OpenMM's
                       benchmark.py builds them (amber20-dhfr, amber20-cellulose, amber20-stmv)
Every system: PME, HBonds; hmass (amu) repartitions hydrogen mass as benchmark.py does (1.5 with its 4 fs step).
"""
import os, sys
import openmm as mm, openmm.app as app, openmm.unit as u

AMBER = {'jac': 'JAC', 'cellulose': 'Cellulose', 'stmv': 'STMV'}
NAMES = ('dhfr', 'apoa1') + tuple(AMBER)

def make(name, cutoff, tol, hmass=None, amber_suite=None):
    """(system, positions, box vectors) - the system's NonbondedForce as built (dispersion correction left to the caller)"""
    hm = None if hmass is None else hmass * u.amu
    if name in AMBER:
        if amber_suite is None: raise SystemExit(f'{name}: pass --amber-suite (the extracted Amber20_Benchmark_Suite directory)')
        prmtop = app.AmberPrmtopFile(os.path.join(amber_suite, f'PME/Topologies/{AMBER[name]}.prmtop'))
        inpcrd = app.AmberInpcrdFile(os.path.join(amber_suite, f'PME/Coordinates/{AMBER[name]}.inpcrd'))
        s = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=cutoff * u.nanometer, constraints=app.HBonds,
                                ewaldErrorTolerance=tol, hydrogenMass=hm)
        box = inpcrd.boxVectors
        s.setDefaultPeriodicBoxVectors(*box)
        return s, inpcrd.positions, box
    if name not in ('dhfr', 'apoa1'): raise SystemExit(f'unknown system {name}: one of {", ".join(NAMES)}')
    D = os.path.join(sys.prefix, 'share/openmm/examples/benchmarks')
    pdb = app.PDBFile(os.path.join(D, {'dhfr': '5dfr_solv-cube_equil.pdb', 'apoa1': 'apoa1.pdb'}[name]))
    ff = app.ForceField('amber14-all.xml', 'amber14/tip3p.xml')
    s = ff.createSystem(pdb.topology, nonbondedMethod=app.PME, nonbondedCutoff=cutoff * u.nanometer,
                        constraints=app.HBonds, ewaldErrorTolerance=tol, hydrogenMass=hm)
    return s, pdb.positions, s.getDefaultPeriodicBoxVectors()
