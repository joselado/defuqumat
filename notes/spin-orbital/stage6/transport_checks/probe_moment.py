"""Is the offset hydrogen chain magnetic at convergence, with and without a U?

Prints the absolute magnetization per cell of ``h-chain-spiral-offset.in`` at a
few wavevectors and two thresholds, then the same with ``U H-1s`` of 3 eV.

With ``walk`` on the command line (log ``probe_moment_walk.log``): the plain
file walked down from the magnetic state of q = 0.40, each SCF started from the
one before (``starting_from``), to see whether a magnetic branch exists at
q = 0.25 that the atomic start does not find.
"""
import sys
import numpy as np
import common

BASE = (common.QE / "h-chain-spiral-offset.in").read_text()
assert "spiral_q(3) = 0.25" in BASE
HUBBARD = "HUBBARD {ortho-atomic}\nU H-1s 3.0\n"

if "walk" in sys.argv[1:]:
    previous = None
    for q in (0.40, 0.36, 0.32, 0.28, 0.25, 0.20):
        text = BASE.replace("spiral_q(3) = 0.25", f"spiral_q(3) = {q!r}")
        more = {} if previous is None else dict(starting_from=previous)
        system, previous, seconds = common.scf(text, conv_thr=1e-13, mixing_beta=0.3,
                                               max_iterations=400, **more)
        print(f"walk  q={q:4.2f} converged={previous.converged} it={previous.iterations:3d} "
              f"|m|={previous.absolute_magnetization:.3e} E={previous.total_energy:.10f} "
              f"{seconds:.0f}s", flush=True)
    for q in (0.25, 0.20):
        text = BASE.replace("spiral_q(3) = 0.25", f"spiral_q(3) = {q!r}")
        system, cold, seconds = common.scf(text, conv_thr=1e-13, mixing_beta=0.3,
                                           max_iterations=400)
        print(f"cold  q={q:4.2f} converged={cold.converged} it={cold.iterations:3d} "
              f"|m|={cold.absolute_magnetization:.3e} E={cold.total_energy:.10f} {seconds:.0f}s",
              flush=True)
    raise SystemExit

for label, tail in (("no U", ""), ("U = 3 eV", HUBBARD)):
    for q in (0.0, 0.1, 0.25, 0.4, 0.5):
        for thr in (1e-9, 1e-13):
            text = BASE.replace("spiral_q(3) = 0.25", f"spiral_q(3) = {q!r}") + tail
            system, result, seconds = common.scf(text, conv_thr=thr, mixing_beta=0.3,
                                                 max_iterations=400)
            print(f"{label:9s} q={q:4.2f} conv_thr={thr:.0e} converged={result.converged} "
                  f"it={result.iterations:3d} |m|={result.absolute_magnetization:.3e} "
                  f"E={result.total_energy:.10f} {seconds:.0f}s", flush=True)
