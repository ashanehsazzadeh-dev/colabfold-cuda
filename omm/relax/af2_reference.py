"""AlphaFold2's own relax (alphafold.relax, as run_alphafold.py calls it) on a predicted PDB: the reference omm's relax
is held to.

  python omm/relax/af2_reference.py --pdb=fold.pdb --out=fold-af2-relaxed.pdb [--cpu] [--json=info.json]

run_alphafold.py's settings: max_iterations 0 (no limit), tolerance 2.39 kcal/mol, stiffness 10 kcal/mol/A^2, no
excluded residues, max_outer_iterations 3. Needs openmm and pdbfixer beside alphafold's own package (jax, haiku).
"""
import argparse, json, time
import numpy as np
from alphafold.common import protein
from alphafold.relax import relax
ap = argparse.ArgumentParser()
ap.add_argument('--pdb', required=True); ap.add_argument('--out', required=True); ap.add_argument('--json', default=None)
ap.add_argument('--cpu', action='store_true'); ap.add_argument('--max-outer', type=int, default=3)
a = ap.parse_args()
prot = protein.from_pdb_string(open(a.pdb).read())
relaxer = relax.AmberRelaxation(max_iterations=0, tolerance=2.39, stiffness=10.0, exclude_residues=[],
                                max_outer_iterations=a.max_outer, use_gpu=not a.cpu)
t0 = time.time()
pdb, debug, violations = relaxer.process(prot=prot)
dt = time.time() - t0
open(a.out, 'w').write(pdb)
info = {k: (float(v) if isinstance(v, (np.floating, float, int)) else v) for k, v in debug.items()}
info.update(seconds=dt, residues_with_violations=int(np.sum(violations)))
print(json.dumps(info))
if a.json: json.dump(info, open(a.json, 'w'))
