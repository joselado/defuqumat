"""One get_bands call over the whole G-M-K-G path of the 3x3 NbSe2 cell, for its peak memory.

This is the Triton test of Phase 1 of plans/memory-management.md. The call that was
killed at 32 GB (MaxRSS 33.5 GB) asked for 140 bands at the 181 points of the path in one
call. With 1f17def4 (a solve that keeps no states walks the k-points) and f6279019 (the
path's per-k tables built in blocks in memory mode on a CPU) the same call should end far
below that. The target of the plan is 16 GB.

The call passes conv_thr = 1e-6, so ethr is about 4e-10 Ry. At the inherited 1e-9 the
same step ran out of its 12 h for a reason that is not memory. nbnd_buffer is 'auto' by
default, so that a point does not spend the whole Davidson budget on the top bands; pass
--buffer 0 for today's solve.

What it prints: the package it imported, the SCF iterations, one line per k-point chunk
(verbose), then the wall time, the steps and unsettled bands per point, ru_maxrss, and
the cgroup's memory.peak when the kernel exposes it. The eigenvalues go to <out>.npz and
the numbers to <out>.json.

    python whole_path_3x3.py <input.in> <checkpoint_dir> <out> [--n 3] [--npts 60]
        [--nbnd 140] [--buffer auto] [--scf-conv 1e-9] [--pseudo-dir DIR]
"""
import argparse
import json
import resource
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np

import defuqumat
from defuqumat import Calculator
from defuqumat.system.kpoints import KPoints


def path(cell, n, npts):
    """G-M-K-G of the primitive zone, in this cell's reciprocal units (wannier_run.py)."""
    prim = np.array([[0, 0, 0], [0.5, 0, 0], [1 / 3, 1 / 3, 0], [0, 0, 0]])
    frac = [prim[0]]
    for a, b in zip(prim[:-1], prim[1:]):
        for t in np.linspace(0, 1, npts + 1)[1:]:
            frac.append(a + t * (b - a))
    frac = np.array(frac) * np.array([n, n, 1])
    return frac @ np.asarray(cell.bg_2pi_alat)


def cgroup_peak():
    """The cgroup v2 memory.peak of this process, in bytes, or None."""
    try:
        line = Path("/proc/self/cgroup").read_text().splitlines()[0]
        folder = Path("/sys/fs/cgroup") / line.split(":", 2)[2].lstrip("/")
        for name in ("memory.peak", "memory.max_usage_in_bytes"):
            if (folder / name).exists():
                return int((folder / name).read_text().split()[0])
    except (OSError, ValueError, IndexError):
        pass
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("input")
    parser.add_argument("checkpoint")
    parser.add_argument("out")
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--npts", type=int, default=60)
    parser.add_argument("--nbnd", type=int, default=140)
    parser.add_argument("--buffer", default="auto")
    parser.add_argument("--scf-conv", type=float, default=1e-9)
    parser.add_argument("--pseudo-dir", default=None)
    args = parser.parse_args()
    buffer = args.buffer if args.buffer == "auto" else int(args.buffer)

    print(f"defuqumat: {defuqumat.__file__}", flush=True)
    pseudo_dir = args.pseudo_dir or str(Path(args.input).resolve().parent)
    calc = Calculator.from_file(args.input, pseudo_dir=pseudo_dir, announce=False)
    t = time.time()
    scf = calc.get_scf(conv_thr=args.scf_conv, checkpoint_dir=args.checkpoint)
    t_scf = time.time() - t
    rss_scf = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    print(f"SCF converged {scf.converged} in {scf.iterations} iterations, {t_scf:.0f} s, "
          f"ru_maxrss {rss_scf / 1e9:.2f} GB", flush=True)

    coords = path(calc.system.cell, args.n, args.npts)
    kp = KPoints(coords=jnp.asarray(coords), weights=jnp.ones(len(coords)) / len(coords))
    t = time.time()
    bands = calc.get_bands(kp, nbnd=args.nbnd, conv_thr=1e-6, nbnd_buffer=buffer,
                           verbose=True)
    t_bands = time.time() - t
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    peak = cgroup_peak()
    steps = np.asarray(bands.davidson_iterations)
    stuck = np.asarray(bands.davidson_unconverged)
    record = dict(npoints=len(coords), nbnd=args.nbnd, buffer_asked=args.buffer,
                  buffer_used=bands.nbnd_buffer, seconds_scf=t_scf, seconds_bands=t_bands,
                  ru_maxrss_after_scf=rss_scf, ru_maxrss=rss, cgroup_peak=peak,
                  converged=bands.converged, steps=steps.tolist(), unsettled=stuck.tolist())
    Path(args.out + ".json").write_text(json.dumps(record, indent=1))
    np.savez(args.out + ".npz", eigenvalues=np.asarray(bands.eigenvalues), coords=coords)
    print(f"bands: {len(coords)} points, nbnd {args.nbnd}, buffer {bands.nbnd_buffer}, "
          f"{t_bands:.0f} s, mean steps {steps.mean():.1f}, max {steps.max()}, "
          f"unsettled points {int((stuck > 0).sum())}", flush=True)
    print(f"ru_maxrss {rss / 1e9:.2f} GB, cgroup peak "
          f"{'n/a' if peak is None else f'{peak / 1e9:.2f} GB'}", flush=True)


if __name__ == "__main__":
    main()
