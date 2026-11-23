# omm

OpenMM on CUDA, open: an engine for molecular dynamics' nonbonded forces, aiming past NVIDIA cuPotential
(whose OpenMM plugin is Apache-2.0 but whose compute core, libcupo.so, is a proprietary binary).

Electrostatics: ESP, Ewald summation with prolate spheroidal wave functions
(Liang, Lu, Barnett, Greengard, Jiang, arXiv:2505.09727) - the method cuPotential's default
"C2 Prolate" splitting is built on.

- `ref/prolate.py` - psi_0^c, the split g(r/rc)/r and its transform chihat
- `ref/esp.py` - numpy ESP (spread, FFT, scale, interpolate with analytic window derivatives;
  short range; self term) and an exact Ewald oracle
- `ref/check_prolate.py`, `ref/check_esp.py` - the split identity, and ESP against exact Ewald

Named the way colabfold-cuda names its ports (af2, af3, ef2; of for OpenFold): omm for OpenMM.

Not published; licence to be chosen.
