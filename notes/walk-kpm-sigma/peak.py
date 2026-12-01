"""The peak of one KPM conductivity against the k-mesh, walked or whole, one process per point.

Usage::

    PYTHONPATH=<checkout> python3 notes/walk-kpm-sigma/peak.py <n> <walked|whole> [ecut_ry]

Eight-atom cubic silicon (``Si.pz-vbc``, nkb = 32) at the starting density, on the
whole ``n x n x n`` grid (the conductivity moves the wedge there), three
directions, N = 8, one random vector, the control variate on. Prints the k-set,
``npwx``, the size lines of :func:`defuqumat.memory.kpm_conductivity_estimate` at
the route's chunk, and three high-water marks: the cgroup's ``memory.peak`` of
the process's own leaf (run it under ``systemd-run --scope``, as
``tools/local/py1.sh`` does) and ``ru_maxrss``, each read once after the setup
(the calculation moved to the whole grid and its Hamiltonian built) and once
after the conductivity. The difference of the two is the step's, the number the
walk is about. A fresh process per point. Then a second, warm call: its own peak
is read through a descriptor that reset ``memory.peak`` before it (cgroup v2,
kernel 6.12 and later), minus ``memory.current`` before it, the step without the
compile.
"""

from __future__ import annotations

import os
import resource
import sys
import time
import warnings
from pathlib import Path


def _own_cgroup():
    try:
        with open("/proc/self/cgroup") as handle:
            for line in handle:
                if line.startswith("0::"):
                    return os.path.join("/sys/fs/cgroup", line.split("::", 1)[1].strip().lstrip("/"))
    except OSError:
        return None
    return None


def _peak():
    leaf = _own_cgroup()
    try:
        with open(os.path.join(leaf, "memory.peak")) as handle:
            cgroup = int(handle.read())
    except (OSError, TypeError, ValueError):
        cgroup = None
    return cgroup, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def main():
    n = int(sys.argv[1])
    arm = sys.argv[2]
    ecut_ry = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0
    import defuqumat
    from defuqumat import Calculator
    from defuqumat.batching import resolve_k_batch
    from defuqumat.kpm.conductivity import run_kpm_conductivity, table_chunk
    from defuqumat.kpm.traces import whole_grid_calculation
    from defuqumat.memory import kpm_conductivity_estimate
    from defuqumat.units import RY_TO_EV

    print("defuqumat", defuqumat.__file__, flush=True)
    root = Path(defuqumat.__file__).parents[1]
    calc = Calculator.from_keywords(
        pseudo_dir=root / "tests" / "data" / "pseudo", announce=False,
        lattice="cubic", a=5.398, pseudos={"Si": "Si.pz-vbc.UPF"},
        atoms=[("Si", p) for p in [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0),
                                   (.25, .25, .25), (.25, .75, .75), (.75, .25, .75),
                                   (.75, .75, .25)]],
        ecut=ecut_ry * RY_TO_EV, kmesh=(n, n, n))
    calculation = calc.calculation
    density = calculation.starting_density()
    whole = whole_grid_calculation(calculation)
    from defuqumat.workflows.nscf import fixed_density_hamiltonians

    fixed_density_hamiltonians(whole, density)  # the setup's own arrays, once
    batch = resolve_k_batch(whole.k_batch)
    chunk = table_chunk(whole, batch, arm == "walked", ndir=3, n_moments=8, variate=True)
    raw, lines = kpm_conductivity_estimate(whole, ndir=3, n_moments=8, chunk=chunk,
                                           variate=True, batch=batch)
    tables_whole, _ = kpm_conductivity_estimate(whole, ndir=3, n_moments=8, chunk=None,
                                                variate=True, batch=batch)
    print(f"mesh {n}^3 nk_whole {whole.system.kpoints.nk} npwx "
          f"{whole.basis.planewaves.npwx} nkb {whole.projectors.nkb} k_batch {whole.k_batch} "
          f"chunk {chunk} projectors {whole.projector_storage}", flush=True)
    for name, size in lines.items():
        print(f"  line {size / 2**20:9.1f} MiB  {name}")
    print(f"  estimate {raw / 2**20:.1f} MiB (whole route {tables_whole / 2**20:.1f} MiB)")
    before = _peak()
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_kpm_conductivity(calc.system, calc.pseudos, density,
                                      calculation=calculation, directions=("x", "y", "z"),
                                      n_moments=8, n_random=1, window=0.4, delta_e=0.01,
                                      fermi_energy=0.3, walk_k=(arm == "walked"),
                                      memory_check="off")
    elapsed = time.perf_counter() - start
    after = _peak()
    # A warm second call, its own peak: cgroup v2 resets ``memory.peak`` for the
    # file descriptor that writes to it (kernel 6.12 and later), so the peak read
    # back through that descriptor is the second call's, without the compile.
    warm = current = None
    leaf = _own_cgroup()
    try:
        with open(os.path.join(leaf, "memory.current")) as handle:
            current = int(handle.read())
        handle = open(os.path.join(leaf, "memory.peak"), "r+")
        handle.write("reset\n")
        handle.flush()
    except (OSError, TypeError, ValueError):
        handle = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_kpm_conductivity(calc.system, calc.pseudos, density,
                             calculation=calculation, directions=("x", "y", "z"),
                             n_moments=8, n_random=1, window=0.4, delta_e=0.01,
                             fermi_energy=0.3, walk_k=(arm == "walked"), memory_check="off")
    if handle is not None:
        handle.seek(0)
        warm = int(handle.read())
        handle.close()
    mib = lambda b: "n/a" if b is None else f"{b / 2**20:.1f}"  # noqa: E731
    print(f"RESULT arm={arm} n={n} nk={whole.system.kpoints.nk} "
          f"cgroup_peak_before={mib(before[0])} cgroup_peak_after={mib(after[0])} "
          f"maxrss_before={mib(before[1])} maxrss_after={mib(after[1])} "
          f"step_cgroup={mib(None if before[0] is None else after[0] - before[0])} "
          f"time={elapsed:.1f}s sigma_xx_max={abs(result.sigma[:, 0, 0]).max():.6e}",
          flush=True)
    print(f"WARM arm={arm} n={n} current_before={mib(current)} warm_peak={mib(warm)} "
          f"warm_step={mib(None if warm is None or current is None else warm - current)}",
          flush=True)


if __name__ == "__main__":
    main()
