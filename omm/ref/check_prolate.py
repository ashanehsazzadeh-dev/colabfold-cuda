import numpy as np, sys; sys.path.insert(0, __file__.rsplit('/',1)[0])
from prolate import Prolate, shape_for
for eps in (1e-3, 5e-4, 1e-4, 1e-5):
    print(f'eps {eps:g}: c = {shape_for(eps):.3f}')
P = Prolate(10.29)
print('mass check', (P.w*P.pt).sum(), ' g(1)=', P.g(1.0), ' g(0.5)=', P.g(0.5))
# chihat concentration: fraction of |chihat|^2 beyond c
k = np.linspace(0, 60, 6001); h = P.chihat(k)
print('chihat(0)', h[0], ' |chihat(c)|', abs(P.chihat(P.c)), ' max |chihat| past 1.2c', abs(h[k > 1.2*P.c]).max())
# 3D identity: the long-range potential g(r/rc)/r is the inverse 3D transform of 4pi/k^2 chihat(k rc)
rc = 1.0
r = np.array([0.1, 0.3, 0.6, 0.9, 1.2])
kk = np.linspace(1e-6, 80, 400001)
phi = (2/np.pi) * np.trapezoid(P.chihat(kk*rc)[None, :] * np.sin(np.outer(r, kk)) / (kk[None, :]*r[:, None]), kk, axis=1)
print('g(r/rc)/r :', np.round(np.array([P.g(x) for x in r/rc])/r, 6))
print('FT^-1     :', np.round(phi, 6))
