# omm

Molecular dynamics on CUDA, open source: OpenMM's physics (amber/CHARMM-style force fields, PME-class electrostatics,
Lennard-Jones, bonded terms, constraints, a Langevin thermostat) with its nonbonded forces computed by ESP - Ewald
summation with prolate spheroidal windows (Liang, Lu, Barnett, Greengard, Jiang,
[arXiv:2505.09727](https://arxiv.org/abs/2505.09727)), the method NVIDIA's [cuPotential](https://docs.nvidia.com/cuda/cupotential)
builds its default splitting on. cuPotential's compute core is a closed binary; this is the whole thing, readable.

Two ways to use it:

- **`omm/openmm`: an OpenMM plugin.** `OmmNonbondedForce` replaces a `NonbondedForce` (PME, a rectangular box) on
  OpenMM's CUDA platform; integrators, constraints, barostats and every other force stay OpenMM's - or, for the most
  speed, `OmmLangevinMiddleIntegrator` takes OpenMM's place as the integrator.
- **`omm-md`: a standalone NVT engine** - the force, the bonded terms, SETTLE/SHAKE constraints and LangevinMiddle
  dynamics in one CUDA graph a few tens of steps long - on a system exported from OpenMM.

## The OpenMM plugin

```
ENV=$CONDA_PREFIX CUDA=/usr/local/cuda omm/openmm/build.sh      # needs OpenMM's CUDA headers (conda's openmm has them)
```

```python
import openmm, sys
sys.path.insert(0, 'omm/openmm'); import omm_openmm
i, nb = next((i, f) for i, f in enumerate(system.getForces()) if isinstance(f, openmm.NonbondedForce))
system.addForce(omm_openmm.NonbondedForce(nb)); system.removeForce(i)
# ... make the Context on the CUDA platform as usual; MonteCarloBarostat, LangevinMiddleIntegrator etc. work unchanged
```

`omm_openmm.NonbondedForce(nb, skin=, skin_h=, overflow=)` takes omm's list settings; left out they are chosen from the
system's size and the integrator's step - and under omm's integrator by timing (below). The force is OpenMM's own Force
class in the plugin, made from the NonbondedForce in place and saved and loaded by OpenMM's XmlSerializer, so there is
no wrapper to build (making it: 0.08 s for STMV's million atoms). It takes everything a
NonbondedForce can be set to:

- every nonbonded method: PME and Ewald (omm's mesh); LJPME (the dispersion's long range on a second mesh: DHFR 1105
  ns/day against stock's 475, forces 3.2e-4 from stock's converged against stock's own 6.3e-4 at the same tolerance);
  CutoffPeriodic (OpenMM's reaction field: the same pair list and kernels with its polynomial where the split's is);
  CutoffNonPeriodic (the same, in an internal box no image comes within the cutoff of - rebuilt bigger when the atoms
  spread toward its edge, and an evaluation that finds them past it takes every pair within the cutoff directly);
  NoCutoff (every pair, 32x32 tiles, exclusions masked in the tile; CutoffNonPeriodic below 5,000 atoms too, with the
  cutoff in the tile - whole DHFR NoCutoff 156 ns/day against stock's 154). The exact methods match stock's forces and
  energy to stock's own mixed-precision error;
- any box OpenMM takes, triclinic too (Modeller's rhombic dodecahedron and truncated octahedron: DHFR at 1479 and 1420
  ns/day against stock's 697 and 665, PME 3.1-3.2e-4 from stock's in double);
- the Ewald error tolerance (below), or given PME parameters (setPMEParameters: omm's split is its own, so it takes the
  accuracy they imply by OpenMM's own rules, alpha = sqrt(-ln(2 tol)) / rc and a grid of 2 alpha L / (3 tol^(1/5)), and
  past its reach hands the force to OpenMM's own kernel); given LJPME parameters (the alpha, as given);
- the LJ switching function, the dispersion correction, the reaction field dielectric, exceptions at the atoms' own
  positions or (setExceptionsUsePeriodicBoundaryConditions) the nearest image;
- global parameters and parameter offsets, updateParametersInContext (below), a reciprocal-space force group and
  setIncludeDirectSpace (below);
- any number of contexts a process and of omm forces a context (two in one context share its device constants, each
  putting its own back at the start of its evaluation), and a context over several GPUs (DeviceIndex "0,1": omm's force
  on the first, which OpenMM sums the others' forces into; omm's integrator hands such a context to OpenMM's step kernel);
- every platform: on CUDA omm's kernels, elsewhere (Reference, CPU, OpenCL) OpenMM's own NonbondedForce kernel;
- boxes from twice the cutoff across (the list's skins cut to fit a small one) of any shape up to
  ~67 million atoms at water's density (65,536 columns, widened as a box widens, of at most 1,024 atoms at the start)
  (DHFR tiled to 850k atoms, and to 149 nm tall: 3.5e-4 - past ~130 nm the mesh's spread goes without its tiles), a barostat squeezing a small box to twice the cutoff (the
  skins cut to fit as it goes); an error - a limit passed - is an OpenMMException, never the process ended;
- nothing an evaluation finds past its room makes it wrong: a group's list past its room has its pairs computed
  directly (and the list grown at the next check), a spread tile past its room is spread straight into the mesh, a
  re-sort whose layout does not fit is not taken (the old layout relisted) and the engine is built again for it.

Double precision: a double-precision context, or an accuracy float cannot reach (a tolerance under 1e-4), takes omm's
double kernels - positions, pairs, exceptions and the mesh in double, the list in float - and its accuracy tiers to
1e-7 (DHFR against stock's classical Ewald in double: 3.4e-6 at 1e-5, 5.9e-7 at 1e-6, 7.9e-8 at 1e-7; the exact methods
6e-8 from stock's double, where stock's mixed precision is 2e-5). DHFR in a double context: 561 ns/day with OpenMM's
integrator and 650 with omm's, stock's 316. Under 1e-7 (or given PME parameters implying it), past omm's reach, OpenMM's
own NonbondedForce kernel computes the force, saying so - stock's numbers, whatever they are (DHFR's PME energy at
1e-8 in mixed precision is 1.1e16 kJ/mol from stock's kernel; classical Ewald or double precision is the way there).

```python
integrator = omm_openmm.LangevinMiddleIntegrator(300, 1, 0.002)   # K, 1/ps, ps; graph_steps=50, seed=, constraint_tolerance=, tune_list=True, constraint_kernel='auto', barostat='device', native_loop=True
```

`native_loop`: where the System is what omm-md runs - one omm force, HarmonicBond, HarmonicAngle, PeriodicTorsion,
RBTorsion and CMAPTorsion forces, CustomBond, CustomAngle, CustomTorsion, CustomCompoundBond, CustomCentroidBond,
CustomExternal, CustomCV and CustomNonbonded forces (below), a CMMotionRemover or none, any constraints (HBonds, AllBonds, HAngles), virtual sites, a
Langevin, Verlet or Nose-Hoover step, no barostat or one whose moves are made on the device (below), mixed or double precision - the graphs are omm-md's own loop: positions and velocities in its own arrays, the bonded terms and the exceptions omm's, its step kernel.
OpenMM's arrays are read at a call's start and written at its end (and around a step taken directly), so everything
between calls - states, checkpoints, setPositions, energies, a force's updateParametersInContext - is as before; the
scheme and the noise are the same, and the positions those of the step on OpenMM's arrays to the forces' rounding
(`test_integrator.py`'s native). `omm_openmm.native_loop(context)` says whether the graphs run it, or why not; any other
System, or `native_loop=False`, is stepped on OpenMM's arrays. The loop's bonded kernel takes every term by the nearest
image: a bonded term without periodic boundary conditions that comes to 0.4 of the box wide (checked at each call's
ends) ends the loop for that context, said once. A custom force - CustomBondForce, CustomAngleForce, CustomTorsionForce
(CHARMM's impropers, a distance restraint), CustomCompoundBondForce, CustomCentroidBondForce (a restraint between
centres of mass; their tabulated functions too), CustomExternalForce (a restraint to a place) - is a kernel of the loop's own,
its expression compiled as OpenMM compiles it (OpenMM's geometry and arithmetic; periodic or not as the force says;
per-term and global parameters), reading the box from the device: so a periodic restraint beside a barostat stays in
the graphs, and the device's barostat takes a CustomExternalForce's energy at each trial (`test_integrator.py`'s
external and custom). Outside the loop OpenMM's kernels evaluate them, a CustomExternalForce's barostat moves are
OpenMM's own, and a periodic one beside a barostat, or a CustomCentroidBondForce, RMSDForce or CustomCVForce, is stepped one step at
a time. An RMSDForce is the loop's too (its superposition solved on the device), and a CustomCVForce whose collective
variables are these custom forces, RMSDForces or harmonic bonds, angles and periodic torsions (metadynamics, umbrella
sampling) as well: each variable's value from its force's kernel, the expression's derivatives - its tabulated bias in
them - in one thread on the device (OpenMM evaluates it on the host), the variables' forces scaled by them; beside the
device's barostat its energy is taken at the trial and its forces after the choice. A force's
updateParametersInContext (a bias table changed every few hundred steps) writes into the arrays the graphs hold - no
capture again: DHFR with a two-variable bias updated every 500 steps 1477 ns/day (1581 with none; 797 on OpenMM's
arrays), 1333 under NPT. Virtual
sites (an average of two or three atoms, out of their plane, local coordinates of up to four atoms, a symmetry copy:
TIP4P, OPC, TIP5P)
are the loop's too - a site's force moved to its atoms, the site placed from them after the step - and the constraint
components past a water or an X-H star run their kernels on the loop's arrays. A force outside the integration's force
groups is no part of the loop's step. A CustomNonbondedForce beside the omm force (CHARMM's NBFIX, a soft-core alchemical term) is
a pair kernel of the loop's, compiled from its expression and run over the engine's own list after the engine's pairs -
per-particle and global parameters, computed values, tabulated functions, the switching function, up to 64
interaction groups, the long-range correction in a barostat's move - where it is periodic with a cutoff within the omm force's and its exclusions are the
omm force's exceptions. One whose every pair energy is A / r^12 - B / r^6 (CHARMM's NBFIX: a table by type), with the
omm force's cutoff and switch and no interaction groups, is not a second kernel at all: its table goes into omm's own
pair kernel with the omm force's Lennard-Jones term (up to 200 classes of atoms) - DHFR with every Lennard-Jones term
in such a table 1676 ns/day (544 stepped by OpenMM's own; 1665 the plain system), ApoA1 560 (202; 580), NPT 1501.
Any other: DHFR with a switched Lennard-Jones term over every pair 1063 (312 by OpenMM's own), ApoA1 347 (173); a few
atoms against the rest (an interaction group: at most 128 such atoms, a pass of their own beside the engine's pairs,
no list) 1676, ApoA1 544 (433). An Ewald tolerance under 1e-4 (the omm force's engine in
double inside a mixed-precision context) is the loop's too: it takes the engine's forces and gives it its positions in
double (DHFR at 2e-5: 407 ns/day against 404 - the engine's pairs in double are the step). A double-precision context is the loop's too -
every force sum, the bonded terms and the custom kernels in double (the bonded and custom forces' parameters the
single-precision values OpenMM's own kernels hold in any context): its step is the step on OpenMM's arrays to
rounding (1e-14 nm in 12 steps; 1e-12 with centroid, CV and pair forces - `test_integrator.py`'s double). What stays on
OpenMM's arrays: more than one omm force,
a SymmetrySite beside a barostat (OpenMM's moves) - and what OpenMM evaluates with the host in every step (a CustomCVForce over other kinds of force,
OpenMM's NonbondedForce, CustomGBForce, CustomHbondForce or CustomManyParticleForce, a CustomNonbondedForce without a
periodic cutoff, another plugin's force) is stepped one
step at a time.

`omm_openmm.VerletIntegrator(0.002)` is the same kernel with no thermostat - OpenMM's VerletIntegrator's positions step
for step (DHFR 1549 ns/day against 1242 with OpenMM's VerletIntegrator over omm's force, stock 698); its kinetic energy
is the half-step velocities', ~1% from OpenMM's Verlet's.

`omm_openmm.NoseHooverIntegrator(300, 1, 0.002)` (K, collision frequency 1/ps, ps; chain_length=3, num_mts=3,
num_yoshida_suzuki=7) is OpenMM's NoseHooverIntegrator - one chain over every atom, its scheme and its chain's
arithmetic - in the same kernel: the positions OpenMM's gives from the same state, step for step, at 1337 ns/day on DHFR
against 671 with OpenMM's own over omm's force (stock 472). The chain's state is not kept in a checkpoint.

`tune_list`: when the force's skin, skin_h and overflow were all left out (and there is no barostat), the run's first
graphs are timed under list settings around the force's own choice - its skins scaled by 0.8 and 1.25, the overflow
caps, then again around a best that moved - and the fastest kept: a few seconds of the run's own steps (a setting
changes the list, not the forces), said once on stderr. A system still settling moves its atoms at another pace:
`omm_openmm.tune_list(context)` after an equilibration times them again. The settings, and with
them the forces' last digits, can then differ from run to run: `tune_list=False`, or settings given to the force, for
runs that must repeat.

OpenMM's LangevinMiddle scheme with its update fused into one kernel a constraint cluster (SETTLE for waters, SHAKE
for the X-H stars HBonds makes), and runs of 50 steps - every force's evaluation included - replayed as one CUDA
graph. Under it omm's force leaves out the exceptions between constrained atoms (the constraints take them) and runs
beside OpenMM's bonded terms. The graph is used when every force in the System is one it knows to be safe in one (the
bonded forces, the custom bonded and external ones, omm's) - it removes a CMMotionRemover's momentum itself; with
one of OpenMM's four Monte Carlo barostats (isotropic, anisotropic, membrane, flexible) its moves are made on the GPU
inside the graphs (`barostat='device'`, below); with `barostat='openmm'` the step that
moves the box is taken directly (OpenMM's barostat as ever) and the steps between are one graph; anything else
(another plugin's force) and it steps one at a time OpenMM's way, the forces' updates included.

The barostat on the device: OpenMM's barostats' move - an axis chosen (the anisotropic and membrane ones'), a volume
change drawn, each molecule moved rigidly by its centre, accepted on dE + P dV - tension dA - N kT ln(V'/V), the
largest change adapted an axis to accept a quarter to three quarters, each barostat's own rules - with no host in it. The trial's energy and forces come from omm's pairs and mesh alone, on the list as it
stands (rebuilt just before, and a trial whose change the list's skins do not cover is not taken): the bonded terms
are inside molecules, which do not change. An accepted move's step integrates from the trial's forces; a rejected
one's from the forces it had. The System's barostat object is read for its pressure, temperature (the context's
parameters, as they are at each `step()` call), frequency and seed, and its own moves are never called;
`omm_openmm.barostat_state(context)` gives the moves tried and accepted and the last move. Taken when the System
has one omm force (whole in the integration's force groups), a CustomExternalForce only in omm-md's loop, and every angle,
torsion and compound bond inside one of OpenMM's molecules (a move keeps a molecule rigid and evaluates no bonded term
again) - virtual sites move with their
molecules (a TIP4P-Ew box: 1179 ns/day against 966, NVT 1270) - otherwise the moves are OpenMM's own, said once. NPT on DHFR: 1402 ns/day against 1133 with OpenMM's moves (NVT 1496;
cuPotential with its own barostat 1312); ApoA1 498 against 435 (465), Cellulose 128.8 against 117.1 (131.6), STMV
53.4 against 48.3 (51.1); DHFR under the anisotropic, membrane and flexible barostats 1397, 1398 and 1427 against
1142, 1145 and 1009 (the flexible one moving molecules rigidly, its default; a trial that shears the box past what the
list's skins cover, or out of reduced form, is not taken). The same move as made from the host: its energy difference within 0.04 kJ/mol of a second
context's at the two states (exact in double precision), and the positions 42 steps on - through an accepted move or a
rejected one - to rounding (test_integrator.py's barostat-move, which also holds each barostat's scales, area change
and choice to OpenMM's rule); the density over 400 ps of DHFR 1023.2 kg/m^3 +- 0.3 against 1022.6-1023.2 with OpenMM's
moves (anisotropic 1023.9 +- 0.4 against 1023.5 +- 0.7, membrane 1022.5 +- 0.7 against 1023.2 +- 0.5). Under OpenMM's own integrators, or `barostat='openmm'`, a move scales
the molecules on the GPU in parallel (OmmBarostat.cuh: OpenMM's kernel walks each molecule's atoms on one thread - a
protein's chain).
Positions, velocities, the box or parameters set between `step()` calls are seen; virtual sites are placed after each
step. Mixed or double precision; seed 0 is a fresh seed, as OpenMM's.

Constraints: waters (SETTLE) and X-H stars (SHAKE) in the unit kernel; anything else - AllBonds' chains, HAngles'
triangles - a block a connected component, its constraints solved inside the kernel (CCMA's approximate inverse,
computed once on the host, at the first step - from the structure's angles where a ring's are not the force field's; every pass and its convergence test on the GPU, where OpenMM's reads back each iteration).
OpenMM's positions step for step under Verlet, the constraints to the tolerance (down to 1e-10), and on DHFR

| ns/day, LangevinMiddle | omm's integrator | OpenMM's, over omm's force |
|---|---:|---:|
| AllBonds, 2 fs | 649 | 371 |
| HAngles, 2 fs | 597 | 343 |
| AllBonds, 4 fs, hydrogens 1.5 amu | 1035 | 697 |
| HAngles, 4 fs, hydrogens 1.5 amu | 892 | 583 |

(ApoA1 AllBonds 307 against 217, Cellulose AllBonds 123 against 77, STMV AllBonds 48 against 31.) A component that
fits one block's shared memory (about 5,800 atoms under AllBonds on an A100) is solved in that block; a larger one - a
chain past ~370 residues, STMV's 30,327-atom RNA - by the same passes as kernels over the whole GPU
(`constraint_kernel='auto'`; `'block'` or `'grid'` for one of them). (The seconds a Context with HAngles takes to make
are OpenMM's own constraint setup, with any integrator.)

What its step kernel does not take - single precision, a context over
several GPUs, a platform other than CUDA - is stepped by OpenMM's own LangevinMiddleIntegrator kernel in its stead, the
same scheme and settings, with the reason printed once (test_integrator.py's not-native: the same dynamics as
OpenMM's integrator to the forces' summation order). The NoseHooverIntegrator takes the same constraints (DHFR
AllBonds 596-662 ns/day against 303 with OpenMM's NoseHooverIntegrator over omm's force, HAngles 549-624 against 286).

On a platform other than CUDA (OpenMM's minimizer moves to Reference when a clashing start's forces are too large for
mixed precision) `OmmNonbondedForce` is computed by OpenMM's own NonbondedForce for the same parameters. The
NonbondedForce's Ewald error tolerance is taken as a bound on the forces' relative error, and omm chooses its split and
window to stay under it (DHFR against PME in double, ns/day with omm's integrator; stock OpenMM at the same tolerance
beside):

| tolerance | omm error | omm | stock error | stock |
|---|---:|---:|---:|---:|
| 5e-4 (OpenMM's default) | 3.1e-4 | 1506 | 6.3e-4 | 661 |
| 3e-4 | 2.0e-4 | 1505 | 3.8e-4 | 657 |
| 2e-4 | 1.2e-4 | 1467 | 2.6e-4 | 636 |
| 1.2e-4 | 7.2e-5 | 1462 | 1.6e-4 | 623 |

Under 1e-4 it is double precision's (below), and under 1e-7 OpenMM's own kernel's. A reciprocal-space force group of its own
(multiple-time-step integrators) and `setIncludeDirectSpace(false)` are taken as OpenMM takes them, with one difference
to know: omm's two parts are its own split, not OpenMM's erfc one, so each group's forces and energy are omm's (its
reciprocal part is 4% of DHFR's force where OpenMM's is 9%) and only their sum matches OpenMM's. The self and
background energies go with the reciprocal group and the dispersion correction with the direct one, as in OpenMM. OpenMM's LJ switching function is taken as OpenMM computes it (and its dispersion correction through
the switch). So are global parameters and parameter offsets (alchemical regions: Context.setParameter between steps,
under omm's integrator too), with OpenMM's own rule for the dispersion correction - kept at the parameters the context
was made with through setParameter, recomputed on an update - and NonbondedForce's updateParametersInContext: in
Python, change the NonbondedForce omm's was made from and call `omm_openmm.updateParametersInContext(force, context)`.
Past OpenMM's own, it takes exceptions added, removed or moved to other particles, the engine built again for them at
the next evaluation; OpenMM's kernel refuses those, and so does omm wherever OpenMM's kernel computes the force (other
platforms, accuracy past omm's reach).
`openmm/test_parity.py` holds each NonbondedForce setting omm takes to stock OpenMM's PME in double.

## omm-md

```
C=/usr/local/cuda; $C/bin/nvcc -O3 -std=c++17 -arch=sm_80 -o omm/omm-md omm/src/md.cu -lcufft
python omm/tools/export_system.py --system=dhfr --out=dhfr.ommsys       # (or jac, apoa1, cellulose, stmv: tools/systems.py)
omm/omm-md --system=dhfr.ommsys --steps=100000 [--dt=0.002] [--check]
```

`--check` compares the forces with OpenMM's (the export carries them) and runs the dynamics until the list hands on
atoms past their half skins, comparing that step's forces with a fresh list's. The list's skins and overflow cap are
chosen by timing at the start unless given (`--skin`, `--skin-h`, `--overflow`).

## Speed

A100-SXM4-40GB, mixed precision, HBonds, 0.9 nm cutoff, 300 K; each pair timed alternately in one sitting; ns/day.
OpenMM 8.4, cuPotential 1.0 (`nv_openmm_plugin`).

omm-md against cuPotential with its own integrator (its fastest configuration):

| system | atoms | step | omm-md | cuPotential | stock OpenMM |
|---|---:|---|---:|---:|---:|
| DHFR (amber14, TIP3P) | 23,558 | 2 fs | **1716** | 1446-1481 | 655 |
| JAC (Amber20 suite) | 23,558 | 2 fs | **1743** | 1380-1448 | 685 |
| ApoA1 | 92,224 | 2 fs | **588** | 523-530 | 242 |
| DHFR | 23,558 | 4 fs, H 1.5 amu | **3080** | 2847-2943 | |
| JAC | 23,558 | 4 fs, H 1.5 amu | **3214** | 2780-2821 | |
| ApoA1 | 92,224 | 4 fs, H 1.5 amu | **1100** | 1039-1048 | |
| Cellulose (Amber20 suite) | 408,609 | 2 fs | 147.3 | **148.2** | 66.1 |
| STMV (Amber20 suite) | 1,067,095 | 2 fs | **60.9** | 57.9 | 23.1 |

The plugin inside OpenMM: under OpenMM's LangevinMiddleIntegrator against cuPotential's force under the same, and
under omm's integrator against cuPotential's force with its own:

| system | stock OpenMM | omm plugin | cuPotential force | omm plugin + omm's integrator | cuPotential + its integrator |
|---|---:|---:|---:|---:|---:|
| DHFR | 657 | **1116** | 1104 | **1671** | 1436 |
| JAC | 684 | 1062 | **1090** | **1705** | 1403 |
| ApoA1 | 241 | **446** | 392 | **580** | 522 |
| Cellulose | 65.9 | **114.6** | 109.0 | **148.6** | 148.1 |
| STMV | 23.2 | **47.1** | 41.8 | **60.5** | 57.9 |
| DHFR, NPT (MonteCarloBarostat) | 542 | 817 | | **1527** | 1316 (its barostat) |
| JAC, NPT | | | | **1462** | 1236 |
| ApoA1, NPT | | | | **538** | 466 |
| Cellulose, NPT | | | | **138.1** | 131.8 |
| STMV, NPT | | | | **56.3** | 50.9 |

(Every system carries a CMMotionRemover at frequency 1; all five arms remove the momentum each step.)
(One sitting, every arm from velocities at 300 K as OpenMM's benchmark.py starts. Under omm's integrator the list's
settings are timed again after 10,000 steps and the timed steps begin once they are chosen (`bench_openmm.py`); its
graphs are omm-md's loop - `native_loop`, above - and on OpenMM's arrays (`native_loop=False`) the NVT five are 1634,
1668, 559, 140.5, 58.7 and the NPT five 1470, 1402, 517, 130.2, 54.2.)

At 4 fs with hydrogens of 1.5 amu, the plugin under omm's integrator against cuPotential with its own:

| system | omm plugin + omm's integrator | cuPotential + its integrator |
|---|---:|---:|
| DHFR | **3030** | 2880 |
| JAC | **3153** | 2825 |
| ApoA1 | **1086** | 1047 |
| Cellulose | 277.1 | **296.2** |
| STMV | 110.4 | **115.7** |

omm-md is 0.6% behind cuPotential on Cellulose and 5% ahead of it on STMV. On Cellulose a step with no list work takes
less than cuPotential's mean; the list's rebuilds (every 10 steps, each most of a step's time) are what is left.
Inside OpenMM the plugin under omm's integrator, its graphs omm-md's loop, is within 2% of omm-md on every system (DHFR
1671 against 1707, JAC 1705 / 1742, ApoA1 580 / 587, Cellulose 148.6 / 147.7, STMV 60.5 / 60.9); on
OpenMM's arrays a step also pays for OpenMM's own bonded kernel and for the state's passes over its arrays (3-6%). (This table is one sitting; the one
above it mixes two, ~1% apart.) Under a barostat the moves are made on the device inside the graphs (above): a move costs about three
steps, most of it the list rebuilt before it and the trial's own evaluation. Density
over 120 ps of DHFR at 1 bar: 1023.9 kg/m^3 under omm's integrator, 1024.4 stock OpenMM, 1024.3 omm's force under
OpenMM's integrator.

## Accuracy and validation

Forces against OpenMM's PME at a 1e-6 tolerance in double precision (relative RMS, all forces):

| | DHFR | JAC | ApoA1 | Cellulose | STMV |
|---|---:|---:|---:|---:|---:|
| omm | 3.1e-4 | 3.1e-4 | 2.9e-4 | 3.6e-4 | 3.5e-4 |
| cuPotential | 3.9e-4 | | 3.6e-4 | 4.2e-4 | |
| stock OpenMM (its default 5e-4) | | | | 5.7e-4 | |

(Cellulose's reference is at 1e-5 and STMV's at 3e-5: OpenMM's PME in double breaks below those.) Dynamics on DHFR at
2 fs against stock OpenMM (`tools/validate.py`): energy drift without a thermostat over 500 ps omm-md +50, the plugin
-152, stock -137 to -158 kJ/mol/ns (the plugin under omm's integrator +42); mean potential energy over 200 ps at 300 K
-298385, -298290, -298250 (+-35) (over 500 ps: the plugin under omm's integrator -298325 +- 23, under OpenMM's -298355,
stock -298237 +- 24); density over 1 ns at 1 bar 1023.0 (the plugin, OpenMM's integrator) and 1022.9 (omm's) against
1022.7 kg/m^3. A TIP4P-Ew box (2078 waters, virtual sites) over 50 ps, four seeds each: stock -96072, the plugin -96071,
with omm's integrator -96100 kJ/mol (stock's own seeds span -95945 to -96166). `openmm/test_integrator.py` holds omm's
integrator to what a user does between steps (the box, positions, CMMotionRemover, barostat, seeds, virtual sites).

## Layout

- `src/` - the engine: `nonbonded.cuh` (pair list, mesh, exceptions), `pairlist.cuh`, `mesh.cuh`, `bonded.cuh`,
  `integrate.cuh`, and the drivers `md.cu` (omm-md) and `nbtest.cu`
- `openmm/` - the plugin (`OmmForce.h`, `OmmForce.cu`, `OmmIntegrator.h`, `OmmIntegrator.cuh`, `OmmBarostat.cuh`, `build.sh`, `omm_openmm.py`) and its tests
- `ref/` - the numpy reference (the prolate split, ESP, exact Ewald) and the checkers holding the CUDA code to it
- `tools/` - `systems.py` (the benchmark systems), `export_system.py`, `validate.py`
- `bench_openmm.py` - stock OpenMM, cuPotential and the plugin on the same systems

Development log, with every measurement and what did not work: [`dev/omm.md`](../dev/omm.md).
