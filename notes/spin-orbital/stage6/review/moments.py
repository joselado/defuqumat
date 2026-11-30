"""Second read of Stage 6b: which number is the length of the moment along a scan?

``magnetization_vector`` of a spiral is the cell integral of the turning-frame
pair, int m_+ exp(+i q.r). For a rigid atomic moment this is the moment times
its form factor at q, so it falls with q while the moment does not change. The
pair q = 0.46 and 0.54 is one state seen from two sides (q and b3 - q, mirror
images), so any number that is a length must agree there. Printed per q on the
hydrogen chain with a U: the modulus of ``magnetization_vector``, the absolute
magnetization int |m|, and the site moment.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runs"))
import stage6  # noqa: E402

OPTIONS = dict(conv_thr=1e-12, mixing_beta=0.3, max_iterations=400)
print("   q    E (Ry)            |int m'|   int |m|    site moment")
for q in (0.25, 0.27, 0.31, 0.35, 0.43, 0.46, 0.5, 0.54):
    _, _, r, _ = stage6.scf(stage6.h_u(q), **OPTIONS)
    site = np.linalg.norm(np.asarray(r.site_moments, dtype=float), axis=1)
    print(f" {q:.2f}  {r.total_energy:.10f}   {np.linalg.norm(r.magnetization_vector):.5f}   "
          f"{float(r.absolute_magnetization):.5f}   {site[0]:.5f}", flush=True)
