# omm

OpenMM's nonbonded forces on CUDA, as open source: electrostatics and Lennard-Jones for molecular dynamics, meant
to plug into OpenMM in place of its `NonbondedForce` and to run faster than both stock OpenMM and NVIDIA's
[cuPotential](https://github.com/NVIDIA/cuPotential) (whose OpenMM plugin is Apache-2.0 but whose compute core,
`libcupo.so`, is a proprietary binary).

**Not built yet.** What is here is the reference the CUDA kernels will be held to:

- `ref/prolate.py` - the prolate spheroidal wave function psi_0^c, the split of 1/r into a short-range part (zero
  past the cutoff) and a smooth long-range part, and that part's Fourier transform
- `ref/esp.py` - ESP electrostatics in numpy (spread the charges onto a mesh with a prolate window, FFT, scale,
  inverse FFT, interpolate forces with the window's derivative; the short-range pairs; the self term), and an
  exact Ewald sum to check it against
- `ref/check_prolate.py`, `ref/check_esp.py` - the split, and ESP against exact Ewald
- `bench_openmm.py` - stock OpenMM against cuPotential on OpenMM's own benchmark systems (DHFR, ApoA1): force
  error against a tight PME reference, and ns/day

The method is ESP, Ewald summation with prolates (Liang, Lu, Barnett, Greengard, Jiang,
[arXiv:2505.09727](https://arxiv.org/abs/2505.09727)), which cuPotential's default "C2 Prolate" splitting is built
on. Development notes: [`dev/omm.md`](../dev/omm.md).
