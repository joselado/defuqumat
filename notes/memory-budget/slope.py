"""The estimate of a step against the memory it really took, for the CPU headroom.

Phase 2 of ``plans/memory-management.md`` compares a step's estimate
(:func:`defuqumat.memory.step_estimate`, built on
:func:`defuqumat.sizing.estimate_size`) with what the process has left, and the
factor in front of the estimate, ``defuqumat.memory.CPU_HEADROOM``, is 1.0 until
it is measured. This script measures it on one input: it runs one SCF and then
one fixed-density solve that **keeps** its states, and prints as JSON, for each
step,

* the step estimate and its lines, and ``estimate_size(...).peak_bytes`` at the
  same dials (the whole run, built lines included);
* the cgroup's ``memory.peak`` of the process's **own** leaf (the task's, which
  holds the peak; the limit sits on an ancestor) before and after the step;
* ``ru_maxrss``, ``VmRSS`` and ``VmHWM`` before and after;
* the largest ``VmRSS`` and ``memory.current`` sampled every 0.2 s **during** the
  step (``during``), which is the step's own peak: the three marks above are
  the whole process's, so a band step that peaks below the SCF shows no rise;
* the limit as :func:`defuqumat.memory.memory_limit` reads it, and every
  :class:`~defuqumat.memory.MemoryBudgetWarning` the step raised.

The plan fits ``peak = baseline + slope x estimate`` over NbSe2 1x1, NbSe2 3x3 and
one larger cell, where the estimate dominates the runtime and the executables.
The slope of the SCF and the slope of the band step are read separately, each
as the step's own sampled maximum (``during``) minus what was resident before it
(``before``), against its step estimate; ``memory.peak`` after the SCF is the
cross-check of the first.

Run (one task, the thread pool pinned by the job script)::

    python notes/memory-budget/slope.py nbse2.in --path G-M-K-G --npoints 60 \\
        --nbnd 40 --out slope-nbse2-1x1.json

Nothing here submits a job.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
import warnings


def _own_cgroup() -> str | None:
    """The process's own cgroup v2 directory, or ``None`` (v1, or no cgroup)."""
    try:
        with open("/proc/self/cgroup") as handle:
            for line in handle:
                hierarchy, controllers, path = line.strip().split(":", 2)
                if hierarchy == "0" and controllers == "":
                    return os.path.join("/sys/fs/cgroup", path.lstrip("/"))
    except OSError:
        pass
    return None


def _read_int(path: str) -> int | None:
    try:
        with open(path) as handle:
            text = handle.read().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def _status(name: str) -> int | None:
    try:
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith(name + ":"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _snapshot() -> dict:
    leaf = _own_cgroup()
    return {
        "time": time.time(),
        "cgroup": leaf,
        "memory_peak": None if leaf is None else _read_int(os.path.join(leaf, "memory.peak")),
        "memory_current": None if leaf is None else _read_int(
            os.path.join(leaf, "memory.current")),
        # Linux reports ru_maxrss in kB.
        "ru_maxrss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "vm_rss": _status("VmRSS"),
        "vm_hwm": _status("VmHWM"),
    }


class _Sampler:
    """The largest ``VmRSS`` and cgroup ``memory.current`` seen **during** one step.

    ``memory.peak``, ``ru_maxrss`` and ``VmHWM`` are high-water marks of the
    whole process, so a band step that peaks below the SCF before it shows a
    rise of zero, and that point would look valid in the fit. A thread reads
    the two current values every ``interval`` seconds while the step runs; XLA
    releases the GIL while it computes, so the thread keeps sampling. A peak
    shorter than the interval can be missed, which is why the high-water marks
    are reported beside it.
    """

    def __init__(self, interval: float = 0.2):
        import threading

        self.interval = interval
        self.stop = threading.Event()
        self.rss = self.current = 0
        self.samples = 0
        leaf = _own_cgroup()
        self.path = None if leaf is None else os.path.join(leaf, "memory.current")
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self):
        self.rss = max(self.rss, _status("VmRSS") or 0)
        if self.path is not None:
            self.current = max(self.current, _read_int(self.path) or 0)
        self.samples += 1

    def _run(self):
        while not self.stop.is_set():
            self._sample()
            self.stop.wait(self.interval)

    def __enter__(self):
        self._sample()
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self._sample()
        return False

    def report(self) -> dict:
        return {"max_vm_rss": self.rss, "max_memory_current": self.current or None,
                "samples": self.samples, "interval": self.interval}


def _estimates(calculation, nbnd, store, *, keep_states, mixer=None):
    from defuqumat.memory import step_estimate
    from defuqumat.sizing import estimate_size

    step, lines = step_estimate(calculation, nbnd, store, keep_states=keep_states,
                                mixer=mixer)
    whole = estimate_size(
        calculation.system, calculation.pseudos, nbnd=int(nbnd),
        k_batch=calculation.k_batch, davidson_basis=calculation.david,
        band_batch=calculation.band_batch, projectors=calculation.projector_storage,
        wfc_store=store, **(mixer or {}))
    return {
        "step_estimate": step,
        "step_lines": lines,
        "peak_bytes": int(whole.peak_bytes),
        "host_bytes": int(sum(whole.host_arrays.values())),
        "nk": int(whole.nk), "nbnd": int(whole.nbnd), "npwx": int(whole.npwx),
        "k_batch": calculation.k_batch, "band_batch": calculation.band_batch,
        "wfc_store": store, "memory_mode": calculation.memory_mode,
    }


def _warned(record) -> list[str]:
    from defuqumat.memory import MemoryBudgetWarning

    return [str(w.message) for w in record if issubclass(w.category, MemoryBudgetWarning)]


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("input", help="a pw.x input file")
    parser.add_argument("--pseudo-dir", default=None)
    parser.add_argument("--path", default=None,
                        help="a band path of point names, e.g. G-M-K-G; "
                             "default: the input's own k-points")
    parser.add_argument("--npoints", type=int, default=60)
    parser.add_argument("--nbnd", type=int, default=None,
                        help="bands of the band step; default: the SCF's")
    parser.add_argument("--conv-thr", type=float, default=None)
    parser.add_argument("--out", default=None, help="also write the JSON here")
    args = parser.parse_args(argv)

    import defuqumat
    from defuqumat import Calculator
    from defuqumat.batching import resolve_scf_wfc_store, resolve_wfc_store
    from defuqumat.memory import memory_limit
    from defuqumat.workflows.nscf import fixed_density_states, threaded_calculation

    report = {"input": os.path.abspath(args.input), "defuqumat": defuqumat.__file__,
              "argv": sys.argv, "slurm": {k: v for k, v in os.environ.items()
                                          if k.startswith("SLURM_MEM")
                                          or k in ("SLURM_JOB_ID", "SLURM_CPUS_ON_NODE")}}
    limit = memory_limit()
    report["limit"] = {"bytes": limit.bytes, "source": limit.source,
                       "read": limit.read, "processes": limit.processes}
    report["start"] = _snapshot()

    options = {} if args.conv_thr is None else {"conv_thr": args.conv_thr}
    calc = Calculator.from_file(args.input, pseudo_dir=args.pseudo_dir,
                                announce=False, **options)
    calculation = calc.calculation
    nbnd_scf = calculation.band_count()
    store = resolve_scf_wfc_store("default", calculation.memory_mode,
                                  calculation.k_batch, calculation.system.kpoints.nk)
    report["scf"] = _estimates(calculation, nbnd_scf, store, keep_states=True,
                               mixer={"mixing_mode": calc.defaults.get("mixing_mode"),
                                      "mixing_ndim": calc.defaults.get("mixing_ndim")})
    report["scf"]["before"] = _snapshot()
    with warnings.catch_warnings(record=True) as record, _Sampler() as sampled:
        warnings.simplefilter("always")
        scf = calc.get_scf()
    report["scf"]["after"] = _snapshot()
    report["scf"]["during"] = sampled.report()
    report["scf"]["warnings"] = _warned(record)
    report["scf"]["iterations"] = int(getattr(scf, "iterations", -1))
    report["scf"]["converged"] = bool(scf.converged)

    kpoints = calc.kpath(args.path, args.npoints) if args.path else None
    moved, system, path, k_batch = threaded_calculation(
        calculation, calc.system, kpoints, "default")
    nbnd = args.nbnd or nbnd_scf
    bands_store = resolve_wfc_store("default", moved.memory_mode)
    report["bands"] = _estimates(moved, nbnd, bands_store, keep_states=True)
    report["bands"]["before"] = _snapshot()
    with warnings.catch_warnings(record=True) as record, _Sampler() as sampled:
        warnings.simplefilter("always")
        _, _, eigenvalues, states = fixed_density_states(
            system, calc.pseudos, scf.density, path, nbnd,
            calc.defaults.get("conv_thr", 1.0e-6), k_batch,
            ns=getattr(scf, "ns", None), tau=getattr(scf, "tau", None),
            becsum=tuple(getattr(scf, "becsum", ()) or ()),
            field=getattr(scf, "magnetic_field", None),
            field_scale=getattr(scf, "field_scale", None),
            calculation=moved, keep_states=True)
    report["bands"]["after"] = _snapshot()
    report["bands"]["during"] = sampled.report()
    report["bands"]["warnings"] = _warned(record)
    report["bands"]["states_shape"] = list(getattr(states, "shape", ()))
    del states, eigenvalues

    text = json.dumps(report, indent=1, default=str)
    print(text)
    if args.out:
        with open(args.out, "w") as handle:
            handle.write(text + "\n")
    return report


if __name__ == "__main__":
    main()
