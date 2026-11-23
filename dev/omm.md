# omm - development notes

Started 2026-11-23. The goal: an open CUDA engine for OpenMM's nonbonded forces (and what it takes around them -
integrator, constraints) faster than NVIDIA cuPotential 0.3.5, whose plugin source is Apache-2.0
(`plugins/openmm/`: the integrator, SETTLE, bonded forces, the barostat) but whose pair and long-range kernels are
`libcupo.so`, a proprietary binary under the NVIDIA Software License Agreement.

## The reference environment (this A100)

`~/md-bench`: OpenMM 8.4.0 (conda-forge) and nv-openmm-plugin 0.3.5 from cuPotential's release conda channel,
built with micromamba. Two workarounds, both needed:

- **glibc.** The plugin needs `GLIBC_2.38` and this box has 2.35. `~/md-bench/run <script>` runs the env's
  python3.12 under conda-forge's glibc 2.39 loader (`sysroot_linux-64`).
- **NVRTC.** The plugin pins CUDA 13.4. OpenMM compiles its kernels at run time, and 13.4's PTX is refused by the
  580 driver (CUDA 13.0): `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`. conda-forge's `cuda-compat` tops out at 13.3, so
  it does not help. `env/lib/libnvrtc.so.13` and `libnvrtc-builtins.so.13.0` point at NVRTC 13.0.88 instead (the
  13.4 files are still in `env/targets`); the lookup is through `$ORIGIN/..`, so `--library-path` alone does not
  reach it. cuPotential's own kernels are prebuilt and unaffected.

## Measured

Force error, relative RMS, against stock PME at tolerance 1e-6 in double precision (1e-7 returns ~1e31 kJ/mol on
ApoA1 - OpenMM's, not ours). amber14 + TIP3P, 0.9 nm cutoff, tolerance 5e-4, mixed precision:

| system | arm | force error | energy vs reference |
|---|---|---:|---:|
| DHFR (23,558 atoms) | stock PME | 6.3e-4 | -1.8 kJ/mol |
| DHFR | cuPotential (prolate) | 3.9e-4 | +1.2 |
| DHFR | cuPotential (its Ewald split) | 6.3e-4 | -1.9 |
| ApoA1 (92,224 atoms) | stock PME | 5.5e-4 | -48.9 |
| ApoA1 | cuPotential (prolate) | 3.6e-4 | +2.2 |

cuPotential's log says how: a **35^3** mesh on DHFR with the prolate split against 56^3 with its Ewald split
(60^3 on ApoA1), and a **direct "compact" convolution on the mesh** (support 11^3 to 22^3) that it times against
cuFFT at setup and picks over it on both systems.

Not yet timed: the GPU was busy with another agent's folds. `bench_openmm.py --steps=` is ready.

## The numpy reference

`ref/esp.py` against exact Ewald (`ewald_exact`, self-consistent to 2.6e-9 in energy and 4.8e-10 in force), 300
charges, 3 nm box, 0.9 nm cutoff:

| c | P | c1 | mesh | energy | force rel RMS |
|---:|---:|---:|---:|---:|---:|
| 9.99 | 5 | 10.99 | 11^3 | 5.4e-5 | 9.4e-4 |
| 9.99 | 6 | 12.00 | 11^3 | 2.1e-5 | 3.4e-4 |
| 11.68 | 6 | 13.00 | 13^3 | 4.2e-6 | 1.6e-4 |
| 14.08 | 8 | 16.00 | 15^3 | 5.6e-7 | 1.1e-5 |

The split identity holds: the long-range part g(r/rc)/r is the inverse 3D transform of 4 pi/k^2 chihat(k rc) to
six digits (`check_prolate.py`). c here is chosen as psi_0^c(1)/psi_0^c(0) = eps, which gives slightly smaller c
than the paper's Table 2 (9.26 against 9.54 at 1e-3).

## Next

1. Time stock and cuPotential (NVT and NPT, DHFR and ApoA1) and profile where each spends a step.
2. CUDA: spread, the mesh convolution (cuFFT and the direct compact form, both), interpolate; then the fused
   short-range LJ + ESP pair kernel with its neighbour list; held to `ref/esp.py` and to stock OpenMM.
3. The OpenMM plugin: a drop-in for `NonbondedForce` (and the integrator, where cuPotential's Apache-2.0 code can
   be taken with attribution).
