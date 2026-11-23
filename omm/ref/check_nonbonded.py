"""ESP nonbonded (numpy) against OpenMM's own PME forces at 1e-6, on an exported system."""
import sys, time, numpy as np; sys.path.insert(0, __file__.rsplit('/', 1)[0])
from nonbonded import load, nonbonded
from esp import ESP
d = load(sys.argv[1]); L = d['box'][0]; assert np.allclose(d['box'], L)
for c, P, c1 in [(9.99, 6, 12.0), (11.68, 6, 13.0)]:
    esp = ESP(L, d['rc'], c, P, c1)
    t = time.time(); E, F, parts, n = nonbonded(d, esp)
    rel = np.linalg.norm(F - d['F'])/np.linalg.norm(d['F'])
    print(f'c {c} P {P} mesh {esp.nf}^3: E {E:.2f} vs OpenMM {d["E"]:.2f} (diff {E-d["E"]:+.2f}), force rel RMS {rel:.2e}, '
          f'{n} pairs, {time.time()-t:.0f}s  ' + ' '.join(f'{k} {v:.1f}' for k, v in parts.items()))
