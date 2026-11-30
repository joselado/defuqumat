"""Is the offset hydrogen chain magnetic at convergence, with and without a U?

Prints the absolute magnetization per cell of ``h-chain-spiral-offset.in`` at a
few wavevectors and two thresholds, then the same with ``U H-1s`` of 3 eV.
"""
import numpy as np
import common

BASE = (common.QE / "h-chain-spiral-offset.in").read_text()
assert "spiral_q(3) = 0.25" in BASE
HUBBARD = "HUBBARD {ortho-atomic}\nU H-1s 3.0\n"

for label, tail in (("no U", ""), ("U = 3 eV", HUBBARD)):
    for q in (0.0, 0.1, 0.25, 0.4, 0.5):
        for thr in (1e-9, 1e-13):
            text = BASE.replace("spiral_q(3) = 0.25", f"spiral_q(3) = {q!r}") + tail
            system, result, seconds = common.scf(text, conv_thr=thr, mixing_beta=0.3,
                                                 max_iterations=400)
            print(f"{label:9s} q={q:4.2f} conv_thr={thr:.0e} converged={result.converged} "
                  f"it={result.iterations:3d} |m|={result.absolute_magnetization:.3e} "
                  f"E={result.total_energy:.10f} {seconds:.0f}s", flush=True)
