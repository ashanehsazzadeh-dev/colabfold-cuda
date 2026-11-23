"""omm/nbtest --mesh (the whole nonbonded force on the GPU) against the numpy ESP reference and against OpenMM.

  run omm/ref/check_nonbonded_gpu.py <file.ommsys> [nbtest flags...]
"""
import sys, subprocess, tempfile, os, numpy as np; sys.path.insert(0, __file__.rsplit('/', 1)[0])
from nonbonded import load, nonbonded
from esp import ESP
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
path, extra = sys.argv[1], sys.argv[2:]
arg = lambda k, d: next((type(d)(a.split('=', 1)[1]) for a in extra if a.startswith(f'--{k}=')), d)
out = tempfile.mktemp(suffix='.bin')
r = subprocess.run([os.path.join(here, 'nbtest'), f'--system={path}', f'--out={out}', '--mesh', *extra], capture_output=True, text=True)
print(r.stdout.strip()); assert r.returncode == 0, r.stderr
nf = int(r.stdout.split('mesh ')[1].split('^3')[0])
b = open(out, 'rb').read(); n = np.frombuffer(b, '<i4', 1)[0]
F = np.frombuffer(b, '<f8', 3*n, 4).reshape(n, 3); E = np.frombuffer(b, '<f8', 1, 4 + 24*n)[0]; os.unlink(out)
d = load(path)
esp = ESP(d['box'][0], d['rc'], arg('c', 9.99), arg('P', 5), arg('c1', 12.0), nf=nf)
Er, Fr, parts, _ = nonbonded(d, esp)
rel = lambda a, b: np.linalg.norm(a - b)/np.linalg.norm(b)
print(f'GPU vs numpy (same ESP parameters): energy {E:.2f} vs {Er:.2f} (diff {E-Er:+.3f}), force rel RMS {rel(F, Fr):.2e}')
print(f'GPU vs OpenMM PME 1e-6:              energy {E:.2f} vs {d["E"]:.2f} (diff {E-d["E"]:+.3f}), force rel RMS {rel(F, d["F"]):.2e}')
