"""Prolate spheroidal wave function psi_0^c on [-1,1], its Fourier transform, and the ESP split.

chi(x) = psi_0^c(x) / int_{-1}^{1} psi_0^c        (even, unit mass, supported on [-1,1])
g(s)   = int_{-s}^{s} chi                          (0 at s=0, 1 for s>=1)
1/r    = (1-g(r/rc))/r   [short range, zero past rc]  +  g(r/rc)/r   [long range, smooth]
The long-range part is the potential of a radial charge whose 3D Fourier transform is chi's 1D
transform: 4 pi / k^2 * chihat(k rc).  chihat is concentrated on |k rc| <= c.
"""
import numpy as np
from scipy.special import pro_ang1
from numpy.polynomial.legendre import leggauss

def psi0(c, x):
    x = np.asarray(x, float)
    out = np.zeros_like(x)
    m = np.abs(x) < 1
    out[m] = pro_ang1(0, 0, c, x[m])[0]
    return out

class Prolate:
    """chi, g, and chihat for shape parameter c, by Gauss-Legendre quadrature on [-1,1]."""
    def __init__(self, c, nq=200):
        self.c = c
        t, w = leggauss(nq)
        self.t, self.w = t, w
        p = psi0(c, t)
        self.mass = (w * p).sum()
        self.pt = p / self.mass           # chi at the nodes
    def chi(self, x):
        return psi0(self.c, x) / self.mass
    def g(self, s):
        """int_{-s}^{s} chi, s >= 0 (by quadrature on [0, min(s,1)])"""
        s = np.minimum(np.abs(np.asarray(s, float)), 1.0)
        # map nodes to [0, s]: 2 * int_0^s chi
        tt = 0.5 * (self.t[None, :] + 1) * s[..., None]
        return (self.w[None, :] * psi0(self.c, tt)).sum(-1) * s / self.mass if s.ndim else \
               float((self.w * psi0(self.c, 0.5*(self.t+1)*s)).sum() * s / self.mass)
    def chihat(self, k):
        """int chi(x) e^{-ikx} dx (real, even)"""
        k = np.asarray(k, float)
        return (self.w * self.pt * np.cos(np.multiply.outer(k, self.t))).sum(-1)

def shape_for(eps):
    """c with psi0^c(1)/psi0^c(0) = eps (the paper's rule for the local truncation)."""
    from scipy.optimize import brentq
    f = lambda c: np.log(pro_ang1(0, 0, c, 0.999999)[0] / pro_ang1(0, 0, c, 0.0)[0]) - np.log(eps)
    return brentq(f, 1.0, 60.0)
