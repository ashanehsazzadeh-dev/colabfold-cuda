"""omm/nbtest's short-range forces (pairs + exceptions) against the numpy reference's.

  run omm/ref/check_shortrange.py <file.ommsys> [nbtest flags...]
"""
import sys, subprocess, tempfile, os, numpy as np; sys.path.insert(0, __file__.rsplit('/', 1)[0])
from nonbonded import load, short_range, exceptions
from esp import ESP
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
path, extra = sys.argv[1], sys.argv[2:]
c = next((float(a[4:]) for a in extra if a.startswith('--c=')), 9.99)
out = tempfile.mktemp(suffix='.bin')
r = subprocess.run([os.path.join(here, 'nbtest'), f'--system={path}', f'--out={out}', '--short', *extra], capture_output=True, text=True)
print(r.stdout.strip()); assert r.returncode == 0, r.stderr
b = open(out, 'rb').read(); n = np.frombuffer(b, '<i4', 1)[0]
F = np.frombuffer(b, '<f8', 3*n, 4).reshape(n, 3); E = np.frombuffer(b, '<f8', 1, 4 + 24*n)[0]; os.unlink(out)
d = load(path); esp = ESP(d['box'][0], d['rc'], c, 6, 12.0)
Es, Fs, npairs = short_range(d, esp, d['pos']); Ex, Fx = exceptions(d, esp, d['pos'])
Fr = Fs + Fx; Er = Es + Ex
rel = np.linalg.norm(F - Fr)/np.linalg.norm(Fr); worst = np.abs(F - Fr).max()
print(f'numpy: {npairs} pairs, energy {Er:.3f}; GPU energy {E:.3f} (diff {E-Er:+.3f}, rel {abs(E-Er)/abs(Er):.1e}); '
      f'force rel RMS {rel:.2e}, worst atom component {worst:.3f} kJ/mol/nm (of max {np.abs(Fr).max():.0f})')
