# Performance and many cores

In this page we compute the same small ground states in several ways: with the
kernels compiled or not, with one k-point or all k-points at once, in the two
memory modes and on several cores. We will see that the energy does not
change, and that only the time and the memory do. The measured timings, on
many cells and against other codes, are in
[PERFORMANCE.md](https://github.com/joselado/defuqumat/blob/master/PERFORMANCE.md).

## Where the time goes

Let us first ask where an SCF spends its time. At each iteration we solve one
eigenproblem per k-point,

$$
\hat H_{\mathbf k}\,|\psi_{n\mathbf k}\rangle
  = \varepsilon_{n\mathbf k}\,\hat S\,|\psi_{n\mathbf k}\rangle ,
\qquad
n(\mathbf r) = \sum_{\mathbf k} w_{\mathbf k} \sum_n f_{n\mathbf k}\,
  |\psi_{n\mathbf k}(\mathbf r)|^2 ,
$$

and the k-points only meet in the sum that gives the density and, in a
metal, in the Fermi level. So the
k-points are independent problems, which is where the parallel work is. Inside
one k-point the work is a chain of small steps, one Fourier transform per band
and small matrix products, and many threads do not help much there. This is
why the code gives each process only a few threads, and leaves the other
cores for the k-point pools of the section on pools.

The settings that decide this are environment variables, and they have to be
set before Python imports `defuqumat`. A normal launch on a CPU is

```bash
export DEFUQUMAT_THREADS=4          # threads of one process
export JAX_PLATFORMS=cpu            # stay on the CPU even if a GPU is visible
python3 run.py
```

where `run.py` is a normal script with `Calculator.from_file(...)`. In a
script, you can also set them with `os.environ` before the import. The
variables are:

- **`DEFUQUMAT_THREADS`**: how many CPUs one process uses. If you do not set
  it, the code uses 4, because more threads on one k-point were measured to be
  slower. `0` or `off` leaves the CPUs as they are. The code only reduces the
  set of CPUs it gets from `taskset` or Slurm, it never adds to it.
  `OMP_NUM_THREADS` does not set the number of threads here. A long run that
  stops and uses no CPU at all is a known stall of the thread pool at a small
  number of threads, and the cure is a larger `DEFUQUMAT_THREADS`, such as 8.
- **`JAX_PLATFORMS`**: `cpu` or `cuda`. If you do not set it, the code runs on
  a GPU when it finds one.
- **`DEFUQUMAT_CACHE_DIR`**: the folder where the compiled kernels are kept
  between runs, `~/.cache/defuqumat/jax` if you do not set it. `off` switches
  the cache off.
- **`DEFUQUMAT_MEMORY_MODE`**: `speed` or `memory`, the memory mode of the
  whole process, see below.
- **`DEFUQUMAT_K_BATCH`** and **`DEFUQUMAT_BAND_BATCH`**: how many k-points
  and how many bands are computed at the same time, see below. `all` means all
  of them.
- **`DEFUQUMAT_POOLS`**: the number of processes one calculation runs as, see
  the section on pools.
- **`DEFUQUMAT_MEM_FRACTION`**: the part of the GPU memory the code may take,
  0.9 if you do not set it. Use `off` when another program shares the card.
- **`DEFUQUMAT_GATHER_BUDGET`**: the size in MB above which each
  symmetrisation walks the symmetry operations one at a time, instead of
  holding a copy of the field for every operation. It is 64 if you do not set
  it, and `0` means that it always walks. The result changes only in its last
  digits.

Why is the first run of a script slow? The code is written in JAX, which
compiles each kernel the first time it meets it, for the shapes of this
crystal. Here we switch the cache off and compute the same SCF twice in one
process:

```python
import os
os.environ["DEFUQUMAT_CACHE_DIR"] = "off"   # no kernels from earlier runs

import time
from defuqumat import Calculator

for run in (1, 2):
    calc = Calculator.from_file("docs/figures/bands_silicon/si.in",
                                pseudo_dir="tests/data/pseudo")
    start = time.perf_counter()
    scf = calc.get_scf()
    print(f"run {run}: {time.perf_counter() - start:5.1f} s, "
          f"E = {scf.total_energy:.10f} Ry")
```

```
run 1:  10.7 s, E = -15.8392999169 Ry
run 2:   0.5 s, E = -15.8392999169 Ry
```

The first SCF takes 10.7 s and the second takes 0.5 s, with the same energy
to the last digit, so about 95% of the first run is compilation and not
physics. The second run reuses the kernels of the first, since the crystal,
the cutoff and the mesh are the same. With the cache switched on, as it is if
you do not set `DEFUQUMAT_CACHE_DIR`, the kernels are also kept on the disk,
so a second script with the same shapes does not compile them again. This is
why a time you measure has to be the time of a second call, never of the
first one. These times are from one desktop computer. On yours the two numbers
will be different, but the first run will still be much longer than the
second.

## How many k-points at once: `k_batch`

We now choose how many k-points are solved at the same time. This is
`k_batch`. With `k_batch=1` the code solves one k-point after the other,
so the memory holds the work of one k-point. With
`k_batch=None` it solves all k-points in one step, which needs the memory of
all of them at once. Here we take silicon on its $6\times6\times6$ mesh and
compute the SCF both ways:

```python
from defuqumat import Calculator

for k_batch in (1, None):
    calc = Calculator.from_file("docs/figures/bands_silicon/si.in",
                                pseudo_dir="tests/data/pseudo", k_batch=k_batch)
    scf = calc.get_scf()
    print(f"k_batch={k_batch}: {calc.system.kpoints.nk} k-points, "
          f"{scf.iterations} iterations, E = {scf.total_energy:.12f} Ry")
```

```
k_batch=1: 28 k-points, 7 iterations, E = -15.839299916939 Ry
k_batch=None: 28 k-points, 7 iterations, E = -15.839299916939 Ry
```

Both runs take 7 iterations and give the same total energy to all twelve
printed digits, which is what we expect, since `k_batch` changes only the
order of the work and not the equations. The 28 k-points are the irreducible
part of the shifted $6\times6\times6$ mesh.

The values of `k_batch` are:

- **`1`**: one k-point at a time. This is the default on a CPU, where it is
  also the fastest choice.
- **an integer**: this number of k-points at a time.
- **`None`**: all k-points at once. On a CPU this is slower and needs more
  memory, and on a GPU it is the fastest choice when it fits.
- **`"fit"`**: on a GPU, the largest number of k-points that fits on the
  card. This is the default in the `memory` mode on a GPU. On a CPU it gives
  one k-point at a time.

You give `k_batch` to the `Calculator`, or set `DEFUQUMAT_K_BATCH` for the
whole process. The bands have the same kind of setting, `band_batch`, which is
one band at a time on a CPU and all bands on a GPU.

## One switch for the memory: `memory_mode`

On a GPU the first question is whether the calculation fits on the card.
`memory_mode` answers it with one setting, and it chooses the other settings
for you. `"speed"` keeps everything on the card at once. `"memory"` keeps only
a part of the k-points on the card, computes the projectors of the
pseudopotential only when they are used, and keeps the wavefunctions in the
memory of the host when not all k-points fit on the card at once. Before a run, `calc.estimate()` tells us what it will cost,
without allocating anything:

```python
from defuqumat import Calculator

for mode in ("speed", "memory"):
    calc = Calculator.from_file("docs/figures/bands_silicon/si.in",
                                pseudo_dir="tests/data/pseudo", memory_mode=mode)
    size = calc.estimate()
    print(f"{mode:6s}  k-points at once {size.k_batch} of {size.nk}, "
          f"bands at once {size.band_batch}, projectors {size.projectors}, "
          f"peak {size.peak_bytes / 2**20:.1f} MB")
print(f"all k-points at once: peak {size.at_k_batch(None).peak_bytes / 2**20:.1f} MB")
```

```
speed   k-points at once 1 of 28, bands at once 1, projectors store, peak 5.7 MB
memory  k-points at once 1 of 28, bands at once 1, projectors rebuild, peak 4.8 MB
all k-points at once: peak 18.4 MB
```

On a CPU both modes solve one k-point and one band at a time, so in the SCF
the only difference is the projectors, which the `memory` mode builds again
when it needs them instead of keeping them for all 28 k-points. This takes the peak
from 5.7 MB to 4.8 MB. If we instead solve all 28 k-points at once, the peak
grows to 18.4 MB, roughly three times more, and this is the memory that grows
with the k-mesh. For two atoms all of these numbers are small, and they
become the question for a cell of tens of atoms on a dense mesh.

The physics, and so the numbers, are the same in both modes up to round-off.
The default is `"memory"`, on a CPU and on a GPU. On a dense k-mesh the
stored projectors can be the largest array of a run: on a 60x60 mesh of
bilayer NbSe2 they are 82 GB, against 24 GB of wavefunctions. In the `memory`
mode the forces, the stress and the responses also go through the k-points in
chunks. On eight silicon atoms with eight k-points this made the forces and
the stress about 1.5 times slower on a CPU, so `"speed"` is the choice when
the memory is not the question. You give
`memory_mode` to the `Calculator`, or set `DEFUQUMAT_MEMORY_MODE` for the
whole process, and a setting you give for `k_batch` or `band_batch` wins over
the mode. The command `defuqumat size scf.in` prints the same estimate for an
input file, with every array in it, in GiB, so it is useful for large cells.

## Does the next step fit? The memory check

A run that is killed for memory loses the hours before the kill. So before
the SCF and before each fixed-density solve (bands, NSCF, DOS, PDOS) the code
compares two numbers. The first is the estimate of the step, from the same
model as `calc.estimate()`, at the settings the step really uses. The second
is the memory the process has left. This is the memory limit minus what the
process already holds (its resident set). If the estimate is larger, the code
gives a `MemoryBudgetWarning` before the step starts. It changes no setting.

The code reads the memory limit from the first of these that it finds:

- `DEFUQUMAT_MEMORY_LIMIT`, in bytes or with a unit (`32G`, `500M`). This is
  the limit of one process.
- The cgroup of the process. Under Slurm this is the `--mem` of the job. The
  code walks up the cgroup tree, because on Triton the cap sits on a parent of
  the cgroup of the process.
- The Slurm variables `SLURM_MEM_PER_NODE` or `SLURM_MEM_PER_CPU`.
- The free memory of the machine (`MemAvailable`).

With k-point pools (`DEFUQUMAT_POOLS`) on one node, all pools share the memory
of the node. So each pool gets the limit of the node divided by the number of
pools on it. Rank 0 decides, so all pools warn or stop together.

Here we give the process a limit of 500 MB, which is below what it already
holds after the SCF, and then ask for a band path of 100 points:

```python
import os
import warnings

from defuqumat import Calculator

calc = Calculator.from_keywords(
    lattice="fcc", a=5.43,
    atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=163.3, kmesh=(4, 4, 4), announce=False,
)
calc.get_scf()
os.environ["DEFUQUMAT_MEMORY_LIMIT"] = "500M"
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    calc.get_bands(calc.kpath("L-G-X", 100), nbnd=12)
print(caught[0].message)
```

```
a fixed-density solve of 12 bands on 100 k-points: the estimated working set is 8.2 MiB (k_batch=1, band_batch=1, wfc_store='device', nbnd=12, 100 k-points; largest: eigensolver buffer and starting block (or the start) 4.3 MiB, wavefunctions (nspin,nk,nbnd,ndim) 3.6 MiB, fields on dense grid 0.2 MiB), and this process has -104.4 MiB left: the limit is 500.0 MiB from DEFUQUMAT_MEMORY_LIMIT, minus 604.4 MiB resident. Fewer bands (nbnd) or k-points lower it, and wfc_store='stream' (DEFUQUMAT_WFC_STORE=stream) walks the k-points one chunk at a time. The estimate is a floor (defuqumat.sizing), so a run this close may still die. memory_check='off' (or DEFUQUMAT_MEMORY_CHECK=off) silences this, 'refuse' stops the run here.
```

The message says where the limit comes from and which setting to change.
The resident set, about 600 MB, is mostly the Python and JAX runtime and the
compiled code, which no estimate counts. On a cell of two atoms it is much
larger than the step itself, which is 8.2 MiB here. So the check matters for
large cells, where the states are the largest part of the memory. The
resident set and so the number left change a little from run to run.

The switch is `memory_check`, given to the `Calculator`, to `get_scf` or to
`get_bands` and its relatives, or set for the whole process with
`DEFUQUMAT_MEMORY_CHECK`. It takes three values. `"warn"` is the default.
`"off"` checks nothing. `"refuse"` raises `MemoryBudgetExceeded` before the step
instead of warning. On a GPU the check uses the free memory of the card, and it
warns where the code already chose the smallest chunk and found that even this
does not fit. Changing `memory_check` does not run the SCF again.

The estimate is a lower bound. It does not count compiled code or the
temporary memory of XLA, so a run can still die close to the limit. We will
measure how far the real peak is above the estimate on large cells, and until
then the check only warns by default.

## Many cores: k-point pools

We now run one calculation on several cores. With `DEFUQUMAT_POOLS` the
calculation runs as that number of processes, the pools, and each pool solves
its own part of the k-points. The pools add up the density and share it at
every iteration, so the result is the result of one process, up to the order
in which the k-points are added. You do not change the script. Here we take
silicon with one atom moved away from its site, so it has fewer symmetries and
more k-points, and `run.py` is:

```python
from defuqumat import Calculator
from defuqumat.parallel import current_pools

calc = Calculator.from_file("docs/figures/forces_relaxation/si-displaced.in",
                            pseudo_dir="tests/data/pseudo")
scf = calc.get_scf()
forces = calc.get_forces()
pools = current_pools()
if pools.rank == 0:
    print(f"{pools.size} pool(s), {calc.system.kpoints.nk} k-points: "
          f"E = {scf.total_energy:.10f} Ry, max force {forces.max_force:.10f} Ry/bohr")
```

We run it once as one process, and then as two pools on one machine. Each
pool gets its rank, and all pools get the address of the first one:

```bash
python3 run.py

export DEFUQUMAT_POOLS=2 DEFUQUMAT_COORDINATOR=localhost:23456 DEFUQUMAT_THREADS=1 JAX_PLATFORMS=cpu
DEFUQUMAT_POOL_RANK=0 python3 run.py &
DEFUQUMAT_POOL_RANK=1 python3 run.py
wait
```

```
1 pool(s), 18 k-points: E = -15.7874037086 Ry, max force 0.0603966971 Ry/bohr
[Gloo] Rank 0 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1
[Gloo] Rank 1 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1
2 pool(s), 18 k-points: E = -15.7874037086 Ry, max force 0.0603966971 Ry/bohr
```

The two `[Gloo]` lines are printed by the library that connects the pools,
and they say that each pool found the other one. One process and two pools
give the same energy and the same largest force to all printed digits, so
the pools change where the 18 k-points are solved and nothing else.

Under Slurm, the rank and the address come from the job, so the launch is

```bash
#SBATCH --signal=TERM@600
export DEFUQUMAT_POOLS=$SLURM_NTASKS DEFUQUMAT_THREADS=$SLURM_CPUS_PER_TASK
srun python3 run.py
```

with one Slurm task per pool and `--cpus-per-task` threads in each. The best
use of the cores is many pools with one or two cores each, since the threads
of one k-point give little. A calculation without symmetry, for example a
magnet with spin-orbit coupling, has the whole mesh as its k-points, and this
is where pools give the most. The ground state, the forces, the stress, the
relaxations, the band structure, the NSCF run and the density of states run
with pools, also for a spin spiral, a magnetic field and a
constrained moment. If you give `checkpoint_dir`, the SCF writes a checkpoint,
and it can continue with any number of pools, also with one process. The line
`#SBATCH --signal=TERM@600` asks Slurm for a SIGTERM ten minutes before the end
of the job, and then all pools stop at the same iteration, write their
checkpoint and stop with the error `CheckpointedOnSignal`.

## GPUs

The same script runs on a GPU without any change, once JAX is installed with
GPU support. On a GPU two
defaults change: `k_batch` is `"fit"` and all bands of a k-point are computed
at once. `memory_mode` is `"memory"`, as on a CPU. In the `memory` mode, the memory on
the card grows very little with the k-mesh, so a dense mesh fits on a small card.
If you ask for `"speed"` and leave the other settings to it, the code first estimates the memory, and if the
calculation would not fit on the card it uses `"memory"` instead and gives a
warning. With `band_precision="single"` the bands of the SCF are computed in
single precision, while the density, the potential and the energies stay in
double precision. With `band_precision="mixed"` the SCF starts in single
precision and changes the bands to double precision in the same run, at the
first iteration whose threshold single precision cannot reach, so the state it
converges to is a double one. This is a mode for speed only, and no result in
this guide was computed in it. By default the code takes 90% of the memory of the card,
and `DEFUQUMAT_MEM_FRACTION=off` gives the default of JAX, which is what you
want when another program uses the same card. The speedups we measured on
several cards are in
[PERFORMANCE.md](https://github.com/joselado/defuqumat/blob/master/PERFORMANCE.md).

!!! note "Limits"
    With pools, only `get_scf`, `get_forces`, `get_stress`, `get_relax`,
    `get_bands`, `get_nscf` and `get_dos` run. Every other method gives an
    error that names it. More pools than k-points give an error in the SCF.
    A band path or a grid with fewer k-points than pools runs, but each pool
    then solves all of it. With pools, `scf_solver='newton-krylov'` runs with
    its default Jacobian, `jvp='finite-difference'`. With `jvp='autodiff'` or
    `jvp='sternheimer'` it gives an error. A warm-up with
    `warmup_mixing='ldos'` also gives an error with pools, and so does
    `band_precision='mixed'`, because neither is written for pools yet. The
    default warm-up, `warmup_mixing='kerker'`, runs. The forces and the stress give an
    error with a `method` other than the default `"autodiff"`. A starting state
    (`starting_from`) from a run with pools also works when the k-points are
    shared out differently in the new run. The states move to the pool that
    needs them. A starting state from a run with pools, given to a run without
    pools, gives an error. In that case you start from its density.

    A fixed-spin-moment run (`constrained_magnetization = 'fsm'`, `'atomic fsm'`
    or `'atomic fsm direction'`) also writes a checkpoint. This field changes at
    every iteration, so the checkpoint stores the field that the scheme reached,
    and a restart continues from that field. On bcc iron the restarted run takes
    the same 26 iterations as a run without a stop. If you load such a state
    yourself with `load_state`, you give `calculation=`, because the rest of the
    field comes from the input file.
    An applied field and a penalty constraint are saved normally.
    `checkpoint_every`, the number of iterations between two checkpoints (10
    if you do not give it), must be at least 1. A run that continues from its
    checkpoint gives an error if you also give `magnetization`, because the
    run already has its own. A checkpoint holds the wavefunctions, which can
    be tens of gigabytes on a large cell, so you put `checkpoint_dir` on a
    scratch directory. We have not timed the default of 10 on a large cell, so
    you may need to set `checkpoint_every` yourself.

    A checkpoint is read only by the run that wrote it. If you give
    `checkpoint_dir` when you create the calculator, it is the directory of
    `get_scf` of this calculator, and `get_relax` keeps the files of the
    relaxation there too. A calculator that you derive from it with
    `with_positions`, `with_cell`, `with_kpoints`, `with_system`, `with_spin`,
    `with_moments`, `with_turning_moments` or `relaxed` is another run, so it does not get the
    directory, and the code gives a warning. To write a checkpoint for the
    derived calculator you give it a directory of its own in the call,
    `child.get_scf(checkpoint_dir=...)`. The same holds for `mixing_from`.
    `get_spiral_scan`, `get_relaxed_anisotropy` and
    `get_magnetoelectric_tensor` run several ground states in one call, so they
    also do not take the directory of the calculator. If you give
    `checkpoint_dir` in the call (for the magnetoelectric tensor, in
    `scf_options`), or turn on the automatic checkpoint below, each value gets
    its own folder, `scan-<kind>-<digest>/q_0_0_0.25` for a wavevector. The
    digest is made from the input, the whole list of values in its order, and
    the walk (`warm_start` of the scan, `chain` of the tensor). This is
    because in a warm walk each point starts from the point before, so the
    order can decide which solution a point reaches. If a scan stops at its
    fifth point and you run the same command again, the first four points
    continue from their converged states and take one iteration each on the
    cells we measured, and the
    fifth continues from its last checkpoint. In a warm walk, a point that
    was started from a point that had not converged starts again, with a
    warning, once the point before it has converged, and so do the points
    after it. Another list, another order or
    another walk uses another folder and starts again. A scan keeps one
    state for each value, and the code deletes none of them. A checkpoint also
    stores what decides the ground state. This is
    the positions, the cell, the pseudopotentials, the cutoffs, the k-points,
    the starting moments and angles, the Hubbard input, the field, the spiral
    wavevector, `soc_scale`, the seeds you give, and `rotate_moments` and
    `turn_sites` when you use them. `conv_thr` and the mixing
    are not in it, so a rerun with a tighter `conv_thr` still continues. If you
    give the same directory to another run, the code checks this before it
    reads anything. By default it gives a warning that names what differs,
    and the run starts from its own start. With `checkpoint_mismatch='raise'`,
    or `DEFUQUMAT_CHECKPOINT_MISMATCH=raise` in the shell, it gives an error
    instead. A converged run also writes its state, so the same command again
    takes one iteration. A directory for each run is still the clean way.

    An automatic checkpoint exists and is off by default. With
    `DEFUQUMAT_AUTO_CHECKPOINT=on`, or `auto_checkpoint=True`, an SCF without
    `checkpoint_dir` writes to `./defuqumat-checkpoints/<digest>/`, where the
    digest is made from what decides the ground state, and
    `DEFUQUMAT_CHECKPOINT_ROOT` moves these folders. The code never deletes
    them. A run that starts from the state of another run does not use them.
    The runs inside a relaxation or another workflow do not use them either,
    except the three scans above, which make their own scan folder there.

    While an SCF with a checkpoint runs, named or automatic, a SIGTERM does
    not stop the process at once. The SCF first finishes the iteration it is
    in, and writes its state. Then it prints a line that names the folder, and
    the SIGTERM goes on to the handler the process had before, so a normal
    script then ends as a SIGTERM ends it (exit code 143). If that handler
    does not stop the process, the SCF stops with the error
    `CheckpointedOnSignal`. If the state could not be written, nothing says
    that it was. A scheduler sends a SIGTERM some time before it kills a job
    at its time limit. The iteration in progress and the write must fit in
    that time, so on a large cell you ask for the signal earlier, with the
    `--signal` option of `sbatch`. Then the same command continues from that
    iteration. Without a checkpoint, or if the process ignores SIGTERM, a
    SIGTERM acts as before. The solve of a `scf_solver` such as
    `'newton-krylov'`, which comes before the mixing loop, does not catch the
    SIGTERM.

    `k_batch="fit"` is chosen for the k-points of the SCF, and a band path or
    an NSCF run uses the same number. It grows the number of k-points only when
    all the bands of one k-point fit on the card, otherwise it stays at one
    k-point. A function that gets `k_batch="fit"` as an argument with no
    crystal to size it gives an error. `DEFUQUMAT_K_BATCH=fit` gives no error
    there. A batch of k-points runs each Davidson step until the slowest
    k-point of the batch has converged. This changes only the speed, and only
    if the k-points need different numbers of steps, which they did not on any
    cell we measured.

    The memory mode only reduces the memory that grows with the k-mesh. The
    memory of one k-point, of the dense grid or of the augmentation charges of
    an ultrasoft or PAW dataset is the same in both modes. The memory of the
    host has to hold all the wavefunctions. If you give your own `k_batch` or
    `projectors`, or set `DEFUQUMAT_K_BATCH`, the code does not check that
    `"speed"` fits, and it does not switch to `"memory"`. A solve with more
    bands than the SCF, such as a spectrum, is checked again for its own
    number of bands, and it can switch to `"memory"` or to fewer bands at a
    time for that solve only, with a warning. The piezoelectric tensor with
    `method="zstar_eu"` and the spectra computed as a sum over states still
    move all the wavefunctions to the card. A `memory_mode` you give to a
    `Calculator` sets up that calculator, and its methods after the SCF follow
    the same mode. These are the bands, the NSCF run, the DOS, the PDOS, STM,
    transport, the structure factors, the spiral scan, the topological
    invariants and the optical and magnetic spectra. The magnetic anisotropy
    and the torque do not follow the `memory_mode` of the `Calculator`. They take it
    from `DEFUQUMAT_MEMORY_MODE` and the platform.

    `band_precision="single"` works for the SCF. This includes ultrasoft and
    PAW datasets, spinors, spin-orbit coupling and spin spirals. It also
    includes DFT+U and a meta-GGA, but each one alone in a collinear
    norm-conserving calculation. DFT+U or a meta-GGA together with ultrasoft,
    PAW, spinors or a spiral gives an error. A constrained moment
    (`constrained_magnetization`), an applied magnetic field and a Berry-phase
    field (`lelfield`) also give an error. A saw-tooth field (`tefield`, with or
    without `dipfield`) gives an error too, because we have not measured it in
    single precision. The total energy of TB09 is not a
    physical quantity, in any precision. TB09 is used for its eigenvalues. In
    single precision they are $5.5\times10^{-5}$ Ry from the converged double
    ones, and a double run stopped at the same `conv_thr` is
    $4.8\times10^{-5}$ Ry from them.
    The forces, the stress, every response and the gradient in the spiral
    wavevector give an error on a calculation whose bands are in single
    precision, because a gradient taken through single-precision bands
    carries its round-off as a plausible force. The topological invariants,
    the Berry-phase polarization, the Kubo conductivities, the orbital
    magnetization, the magnetic anisotropy and the torque also give an error
    there. So do the relaxation of the orientation
    (`get_relaxed_orientation`), the first-order spin-orbit term
    (`get_first_order_soc`) and the first-order spin-orbit energy of a spiral
    (`get_spiral_spin_orbit_energy`). This
    also holds for a `Calculator` built with `"mixed"`, which keeps its
    single-precision setup. For these, you converge again in double
    precision, starting from the single-precision result with
    `starting_from`. A `conv_thr` below $10^{-7}$ Ry gives an error in single
    precision, because the energy does not follow it there. In single
    precision the lowest threshold of the eigensolver is
    $4\,\epsilon_{32}\,E_\mathrm{cut}$, with $\epsilon_{32}$ the machine
    precision of float32 and $E_\mathrm{cut}$ the value of `ecutwfc`, because
    $10^{-13}$ Ry would stall the eigensolver at its budget. On a GPU, single
    precision makes the float32 matrix products run at full precision, without
    TF32, for the whole process. A calculation moved to a band path or a
    denser mesh builds its projectors again in double precision, so it runs fully
    in double precision. A calculation moved to new positions, a new cell or a
    new spiral wavevector stays in single precision.

    The code gives a `RuntimeWarning`, once per run, when the eigensolver uses
    its whole budget of 100 steps and leaves bands not converged. The steps of
    each iteration are in `scf.history[i]["davidson_iterations"]`.
    `DEFUQUMAT_ETHR_MIN` sets the lowest threshold of the eigensolver. If you
    do not set it, this threshold is $10^{-13}$ Ry in double precision, as in
    pw.x, and the value above in single precision. A higher value costs
    accuracy in the energy and in the forces.

    On an ultrasoft or PAW dataset, the table of the augmentation charges
    reaches $|\mathbf G| = 2\sqrt{E_\mathrm{rho}}$, with $E_\mathrm{rho}$ the
    value of `ecutrho`, as in pw.x. A strain so large that $|\mathbf G|$ goes
    past this end gives NaN, not a value clamped at the end of the table,
    because a clamped value would look smooth and of the right size but give
    a wrong stress.

    Every number we validated was measured with `projectors="store"`, which
    keeps the projectors in memory. The `memory` mode uses
    `projectors="rebuild"`, which builds them again when they are used.

The notebook for this page is
[03, the eigensolver and performance](https://github.com/joselado/defuqumat/blob/master/notebooks/03_eigensolver_and_performance.ipynb).
