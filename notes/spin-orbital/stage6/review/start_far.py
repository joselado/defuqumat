"""Second read of Stage 6, decision 1: the driver's start when 2 pi q.x_a is large.

The hydrogen chain with a U at q = 0.25, the atom stored at crystal z = 0.3 (the
file, 27 degrees), 1.3 (one lattice vector away, 117 degrees) and 1.8 (162
degrees). The three cells are one crystal up to a translation, so they have one
converged energy. Two cold runs each: the driver's start, and the start with
``ns[1]`` turned by -2 pi q.x_a (passed explicitly).
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runs"))
import stage6  # noqa: E402

from defuqumat.scf import run_scf  # noqa: E402
from defuqumat.scf.driver import Calculation  # noqa: E402
from defuqumat.scf.spiral_transport import SpiralTransport, transport_ns  # noqa: E402

Q = 0.25
OPTIONS = dict(conv_thr=1e-11, mixing_beta=0.3, max_iterations=400)
for z in (0.3, 1.3, 1.8):
    text = stage6.h_u(Q)
    assert " H 0.1 0.05 0.3" in text
    text = text.replace(" H 0.1 0.05 0.3", f" H 0.1 0.05 {z!r}")
    system, pseudos = stage6.build(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculation(system, pseudos)
    lab = SpiralTransport.between(system, (0.0, 0.0, 0.0), (0.0, 0.0, Q))
    arms = (("default", {}),
            ("turned ", dict(starting_density=calc.starting_density(),
                             starting_ns=transport_ns(calc.starting_ns(), calc.hubbard.atoms, lab))))
    for name, start in arms:
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = run_scf(system, pseudos, **start, **OPTIONS)
        first = r.history[0]
        print(f"z = {z}, 2 pi q.x_a = {np.degrees(lab.angles[0]):6.1f} deg, {name}: it={r.iterations:3d} "
              f"converged={r.converged} E={r.total_energy:.10f} int|m|={float(r.absolute_magnetization):.4f} "
              f"first dr2={first['accuracy']:.2e} {time.time() - t0:.0f}s", flush=True)
