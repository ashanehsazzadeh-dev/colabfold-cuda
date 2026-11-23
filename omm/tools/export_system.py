"""Export an OpenMM system's NonbondedForce to omm's flat binary, with OpenMM's own nonbonded forces as reference.

  run omm/tools/export_system.py --system=dhfr|apoa1 --out=<file.ommsys>

Layout (little endian):
  int32 magic 0x4f4d4d31 ('OMM1'), int32 N, int32 nexc
  float64 box[3], cutoff (nm), ewald tolerance
  float64 pos[N][3] (nm), q[N] (e), sigma[N] (nm), epsilon[N] (kJ/mol)
  int32 exc_i[nexc], exc_j[nexc]; float64 exc_qq[nexc] (e^2), exc_sigma[nexc], exc_eps[nexc]
  float64 ref_force[N][3] (kJ/mol/nm) and ref_energy: the NonbondedForce alone, PME at 1e-6 in double precision,
  no dispersion correction
"""
import argparse, os, sys, struct
import numpy as np
import openmm as mm, openmm.app as app, openmm.unit as u

ap = argparse.ArgumentParser()
ap.add_argument('--system', default='dhfr'); ap.add_argument('--out', required=True)
ap.add_argument('--cutoff', type=float, default=0.9)
a = ap.parse_args()
D = os.path.join(sys.prefix, 'share/openmm/examples/benchmarks')
pdb = app.PDBFile(os.path.join(D, {'dhfr': '5dfr_solv-cube_equil.pdb', 'apoa1': 'apoa1.pdb'}[a.system]))
ff = app.ForceField('amber14-all.xml', 'amber14/tip3p.xml')
s = ff.createSystem(pdb.topology, nonbondedMethod=app.PME, nonbondedCutoff=a.cutoff*u.nanometer,
                    constraints=app.HBonds, ewaldErrorTolerance=1e-6)
nb = [f for f in s.getForces() if isinstance(f, mm.NonbondedForce)][0]
nb.setUseDispersionCorrection(False)
assert not nb.getUseSwitchingFunction()
for f in s.getForces(): f.setForceGroup(1 if isinstance(f, mm.NonbondedForce) else 0)   # (swig hands back a new proxy each call: `is` never matches)
N = s.getNumParticles()
q = np.zeros(N); sig = np.zeros(N); eps = np.zeros(N)
for i in range(N):
    qi, si, ei = nb.getParticleParameters(i)
    q[i] = qi.value_in_unit(u.elementary_charge); sig[i] = si.value_in_unit(u.nanometer); eps[i] = ei.value_in_unit(u.kilojoule_per_mole)
E = nb.getNumExceptions()
ei = np.zeros(E, np.int32); ej = np.zeros(E, np.int32); eqq = np.zeros(E); es = np.zeros(E); ee = np.zeros(E)
for k in range(E):
    i, j, qq, sg, ep = nb.getExceptionParameters(k)
    ei[k], ej[k] = i, j; eqq[k] = qq.value_in_unit(u.elementary_charge**2)
    es[k] = sg.value_in_unit(u.nanometer); ee[k] = ep.value_in_unit(u.kilojoule_per_mole)
box = np.array([v[k].value_in_unit(u.nanometer) for k, v in enumerate(s.getDefaultPeriodicBoxVectors())])
pos = np.array(pdb.positions.value_in_unit(u.nanometer))
c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName('CUDA'), {'Precision': 'double'})
c.setPositions(pdb.positions)
st = c.getState(getForces=True, getEnergy=True, groups={1})
F = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole/u.nanometer)
En = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
with open(a.out, 'wb') as f:
    f.write(struct.pack('<3i', 0x4f4d4d31, N, E)); f.write(struct.pack('<5d', *box, a.cutoff, 1e-6))
    for arr in (pos, q, sig, eps): f.write(np.ascontiguousarray(arr, '<f8').tobytes())
    f.write(ei.astype('<i4').tobytes()); f.write(ej.astype('<i4').tobytes())
    for arr in (eqq, es, ee): f.write(arr.astype('<f8').tobytes())
    f.write(np.ascontiguousarray(F, '<f8').tobytes()); f.write(struct.pack('<d', En))
print(f'{a.system}: {N} atoms, {E} exceptions ({(eqq != 0).sum()} with charge, {(ee != 0).sum()} with LJ), box {box} nm, '
      f'nonbonded energy {En:.2f} kJ/mol -> {a.out}')
