"""AlphaFold2's cleaned structure and OpenMM's energies for it, term by term: what omm's relax force field is held to.

  python omm/relax/af2_terms.py --pdb=fold.pdb --out=fold-clean   (writes fold-clean.pdb and fold-clean.json)

The structure is alphafold.relax.amber_minimize.clean_protein's (PDBFixer: OXT, hydrogens at pH 7); the System is
_openmm_minimize's (amber99sb, NoCutoff, HBonds constraints, the heavy-atom restraints at 10 kcal/mol/A^2 to the cleaned
positions). Energies in kJ/mol by force class and forces in kJ/mol/nm, on the Reference platform in double precision.
"""
import argparse, json, io
import numpy as np
import openmm as mm, openmm.app as app, openmm.unit as u
from alphafold.common import protein
from alphafold.relax import amber_minimize
ap = argparse.ArgumentParser(); ap.add_argument('--pdb', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args()
prot = protein.from_pdb_string(open(a.pdb).read())
clean = amber_minimize.clean_protein(prot, checks=True)
open(a.out + '.pdb', 'w').write(clean)
pdb = app.PDBFile(io.StringIO(clean))
system = app.ForceField('amber99sb.xml').createSystem(pdb.topology, constraints=app.HBonds)
amber_minimize._add_restraints(system, pdb, 10 * u.kilocalories_per_mole / u.angstroms ** 2, 'non_hydrogen', [])
names = {}
for k, f in enumerate(system.getForces()):
    f.setForceGroup(k); names[k] = type(f).__name__
c = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName('Reference'))
c.setPositions(pdb.positions)
out = {'energy': {}, 'n_atoms': system.getNumParticles(), 'n_constraints': system.getNumConstraints()}
for k, n in names.items():
    out['energy'][n] = c.getState(getEnergy=True, groups={k}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
st = c.getState(getEnergy=True, getForces=True)
out['total'] = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
out['forces'] = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer).tolist()
for f in system.getForces():
    if isinstance(f, mm.HarmonicBondForce): out['n_bonds'] = f.getNumBonds()
    if isinstance(f, mm.HarmonicAngleForce): out['n_angles'] = f.getNumAngles()
    if isinstance(f, mm.PeriodicTorsionForce): out['n_torsions'] = f.getNumTorsions()
    if isinstance(f, mm.NonbondedForce): out['n_exceptions'] = f.getNumExceptions()
    if isinstance(f, mm.CustomExternalForce): out['n_restrained'] = f.getNumParticles()
json.dump(out, open(a.out + '.json', 'w'))
print({k: round(v, 4) for k, v in out['energy'].items()}, 'atoms', out['n_atoms'], 'bonds', out.get('n_bonds'), 'angles', out.get('n_angles'),
      'torsions', out.get('n_torsions'), 'constraints', out['n_constraints'], 'exceptions', out.get('n_exceptions'))
