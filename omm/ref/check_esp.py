import numpy as np, sys, time; sys.path.insert(0, __file__.rsplit('/',1)[0])
from esp import ESP, ewald_exact
rng = np.random.default_rng(1)
L, N = 3.0, 300
x = []
while len(x) < N:
    p = rng.uniform(0, L, 3)
    if all(np.linalg.norm((p-o) - L*np.round((p-o)/L)) > 0.28 for o in x): x.append(p)
x = np.array(x); q = rng.choice([-1.0, 1.0], N); q -= q.mean()
E0, F0 = ewald_exact(x, q, L)
E1, F1 = ewald_exact(x, q, L, alpha=3.6, mmax=18)
print(f'exact Ewald: E {E0:.8f}, self-consistency dE {E1-E0:.1e}, dF rel {np.linalg.norm(F1-F0)/np.linalg.norm(F0):.1e}')
for c, P, c1, os in [(9.99, 5, 9.99*1.1, 1.0), (9.99, 6, 12.0, 1.0), (11.68, 6, 13.0, 1.0), (14.08, 8, 16.0, 1.0)]:
    esp = ESP(L, 0.9, c, P, c1, os=os)
    t = time.time(); E, F = esp(x, q)
    print(f'c {c:5.2f} P {P} c1 {c1:5.2f} mesh {esp.nf}^3: dE/|E| {abs(E-E0)/abs(E0):.1e}  force rel RMS {np.linalg.norm(F-F0)/np.linalg.norm(F0):.1e}  ({time.time()-t:.1f}s)')
