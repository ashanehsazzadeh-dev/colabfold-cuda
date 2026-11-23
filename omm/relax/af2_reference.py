"""AlphaFold2's own relax (alphafold.relax, as run_alphafold.py calls it) on a predicted PDB: the reference omm's relax
is held to.

  python omm/relax/af2_reference.py --pdb=fold.pdb --out=fold-af2-relaxed.pdb [--cpu] [--json=info.json]

run_alphafold.py's settings: max_iterations 0 (no limit), tolerance 2.39 kcal/mol, stiffness 10 kcal/mol/A^2, no
excluded residues, max_outer_iterations 3. Needs openmm and pdbfixer beside alphafold's own package (jax, haiku).

--deepmind-relax=<dir>: alphafold/relax as google-deepmind/alphafold has it (its *.py there), used in place of the
installed package's - ColabFold's fork converts the tolerance per A (100 kJ/mol/nm) where AlphaFold's own code, every
release and its main, minimizes at 2.39 kcal/mol = 10 (kJ/mol/nm since its 2025-09-02 unit fix).
"""
import argparse, json, os, time
import sys
import numpy as np
ap0 = argparse.ArgumentParser(add_help=False); ap0.add_argument('--deepmind-relax', default=None)
pre, _ = ap0.parse_known_args()
if pre.deepmind_relax:
    # (a directory without DeepMind's files would leave the installed package's - ColabFold's fork - in use, silently)
    for f in ('relax.py', 'amber_minimize.py', 'cleanup.py', 'utils.py'):
        if not os.path.isfile(os.path.join(pre.deepmind_relax, f)):
            sys.exit(f'--deepmind-relax={pre.deepmind_relax}: no {f} there')
    import alphafold.relax
    alphafold.relax.__path__.insert(0, pre.deepmind_relax)
from alphafold.common import protein
from alphafold.relax import relax
ap = argparse.ArgumentParser(); ap.add_argument('--deepmind-relax', default=None)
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
