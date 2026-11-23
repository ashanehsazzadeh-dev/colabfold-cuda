"""ESP electrostatics, numpy reference (Gaussian units: E = 1/2 sum q_i q_j / r, cubic box).

The oracle the CUDA kernels are held to. Exact Ewald (ewald_exact) is the oracle for this.
"""
import numpy as np
from scipy.special import erfc
from prolate import Prolate, psi0

def pairs_min_image(x, L, rc):
    d = x[:, None, :] - x[None, :, :]
    d -= L * np.round(d / L)
    r = np.sqrt((d**2).sum(-1))
    i, j = np.where(np.triu(r < rc, 1))
    return i, j, d[i, j], r[i, j]

def ewald_exact(x, q, L, alpha=3.0, rcut=None, mmax=15):
    """Energy and forces by classical Ewald to ~1e-10 (real space one image, needs rcut <= L/2)."""
    rcut = rcut or 0.5 * L * 0.999
    N = len(q); F = np.zeros((N, 3))
    i, j, d, r = pairs_min_image(x, L, rcut)
    e_r = (q[i]*q[j]*erfc(alpha*r)/r).sum()
    fr = q[i]*q[j]*(erfc(alpha*r)/r**2 + 2*alpha/np.sqrt(np.pi)*np.exp(-(alpha*r)**2)/r) / r
    np.add.at(F, i, fr[:, None]*d); np.add.at(F, j, -fr[:, None]*d)
    m = np.arange(-mmax, mmax+1); M = np.stack(np.meshgrid(m, m, m, indexing='ij'), -1).reshape(-1, 3)
    M = M[(M != 0).any(1)]; k = 2*np.pi*M/L; k2 = (k**2).sum(1)
    A = 4*np.pi/k2*np.exp(-k2/(4*alpha**2))/L**3
    ph = x @ k.T
    S = (q[:, None]*np.exp(-1j*ph)).sum(0)
    e_k = 0.5*(A*np.abs(S)**2).sum()
    # dE/dr_i = q_i sum_k A k Im(conj(S) e^{-i k.r_i})
    F -= q[:, None]*((A[None, :]*np.imag(np.conj(S)[None, :]*np.exp(-1j*ph))) @ k)
    e_s = -alpha/np.sqrt(np.pi)*(q**2).sum()
    return e_r + e_k + e_s, F

class ESP:
    """rc: cutoff; c: split shape; P: window points a dimension; c1: window shape; nf: mesh (None: the paper's rule)."""
    def __init__(self, L, rc, c, P, c1, nf=None, os=1.0):
        self.L, self.rc, self.P = L, rc, P
        self.split = Prolate(c); self.win = Prolate(c1)
        self.nf = nf or int(np.ceil(os * c * L / (np.pi * rc)))
        self.h = L / self.nf
        self.half = P * self.h / 2
        n = self.nf; m = np.fft.fftfreq(n, 1.0/n)
        K = np.stack(np.meshgrid(m, m, m, indexing='ij'), -1) * 2*np.pi/L
        k = np.sqrt((K**2).sum(-1))
        # window transform, 1D: int psi(2x/(Ph)) e^{-ikx} dx = (Ph/2) * mass * chihat_win(k Ph/2)
        w1 = (P*self.h/2) * self.win.mass * self.win.chihat(np.abs(m)*2*np.pi/L*P*self.h/2)
        W = w1[:, None, None]*w1[None, :, None]*w1[None, None, :]
        with np.errstate(divide='ignore', invalid='ignore'):
            G = 4*np.pi/k**2 * self.split.chihat(k*rc)
        G[0, 0, 0] = 0
        self.G = G * self.h**6 / W**2 / L**3

    def window(self, t):
        """phi and dphi/dt for 1D offsets t (any shape)"""
        s = 2*t/(self.P*self.h)
        f = psi0(self.win.c, s)
        ds = 1e-6
        df = (psi0(self.win.c, s+ds) - psi0(self.win.c, s-ds)) / (2*ds) * 2/(self.P*self.h)
        return f, df

    def stencil(self, x):
        n, h, P = self.nf, self.h, self.P
        base = np.floor(x/h - P/2 + 0.5).astype(int) + 0   # first grid index whose point is within the window
        offs = np.arange(P+1)
        idx = base[:, :, None] + offs[None, None, :]           # N,3,P+1
        t = x[:, :, None] - idx*h
        f, df = self.window(t)
        return idx % n, f, df

    def long_range(self, x, q):
        n = self.nf
        idx, f, df = self.stencil(x)
        N = len(q); Q = P1 = idx.shape[2]
        b = np.zeros((n, n, n))
        w = f[:, 0, :, None, None]*f[:, 1, None, :, None]*f[:, 2, None, None, :]
        I = idx[:, 0, :, None, None]; J = idx[:, 1, None, :, None]; K = idx[:, 2, None, None, :]
        np.add.at(b, (np.broadcast_to(I, w.shape), np.broadcast_to(J, w.shape), np.broadcast_to(K, w.shape)), q[:, None, None, None]*w)
        B = np.fft.fftn(b)
        E = 0.5 * (self.G * np.abs(B)**2).sum() / self.h**6 * self.h**6  # |S|^2 = h^6|B|^2/W^2, folded into G
        cgrid = np.real(np.fft.ifftn(self.G * B)) * n**3
        CL = cgrid[np.broadcast_to(I, w.shape), np.broadcast_to(J, w.shape), np.broadcast_to(K, w.shape)]
        gx = df[:, 0, :, None, None]*f[:, 1, None, :, None]*f[:, 2, None, None, :]
        gy = f[:, 0, :, None, None]*df[:, 1, None, :, None]*f[:, 2, None, None, :]
        gz = f[:, 0, :, None, None]*f[:, 1, None, :, None]*df[:, 2, None, None, :]
        F = -q[:, None]*np.stack([(g*CL).sum((1, 2, 3)) for g in (gx, gy, gz)], 1)
        return E, F

    def short_range(self, x, q):
        i, j, d, r = pairs_min_image(x, self.L, self.rc)
        s = r/self.rc
        g = self.split.g(s); chi = self.split.chi(s)
        E = (q[i]*q[j]*(1-g)/r).sum()
        # -d/dr [(1-g)/r] = (1-g)/r^2 + 2 chi(s)/(rc r)
        fr = q[i]*q[j]*((1-g)/r**2 + 2*chi/(self.rc*r)) / r
        F = np.zeros((len(q), 3)); np.add.at(F, i, fr[:, None]*d); np.add.at(F, j, -fr[:, None]*d)
        return E, F

    def __call__(self, x, q):
        El, Fl = self.long_range(x, q); Es, Fs = self.short_range(x, q)
        Eself = -self.split.chi(0.0)/self.rc*(q**2).sum()
        return El + Es + Eself, Fl + Fs
