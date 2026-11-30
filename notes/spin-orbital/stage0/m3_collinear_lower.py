"""Measurement 3, the collinear side on the lower DFT+U branch.

    python3 m3_collinear_lower.py [beta]

The same four cells as ``m3_collinear.py`` (primitive ++ and +-, doubled ++-- and
+--+), now under Elk's mixer (``beta``, default 0.2, up to 800 iterations), the
mixer under which the noncollinear chain leaves the symmetric solution for the
lower one. The primitive ++ cell is the control: it is accepted as the lower
branch only if it gives -82.4435926 Ry with lengths 1.6847 and 1.7406, the held
q = 0 spiral's state. One JSON line per cell to ``m3_collinear_lower.jsonl``.
"""

import json
import sys
import warnings

import numpy as np

import chain
from defuqumat.scf import run_scf

warnings.simplefilter("ignore")
beta = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
CASES = [
    ("prim ++", 1, (1, 1), 4),
    ("prim +-", 1, (1, -1), 4),
    ("double ++--", 2, (1, 1, -1, -1), 2),
    ("double +--+", 2, (1, -1, -1, 1), 2),
]
for tag, cells, signs, kz in CASES:
    system, pseudos = chain.build(chain.collinear_text(cells, signs, kz))
    with chain.Clock() as c:
        result = run_scf(system, pseudos, conv_thr=1e-10, max_iterations=800,
                         mixing_mode="adaptive", mixing_beta=beta)
    terms = result.energy_terms or {}
    m = np.asarray(result.site_moments, dtype=float).reshape(-1)
    last = result.history[-1]
    line = (f"[{tag} adaptive {beta}] converged={result.converged} it={result.iterations} "
            f"E/cell={result.total_energy / cells:.10f} "
            f"(E-Eewald)/cell={(result.total_energy - terms.get('ewald', 0.0)) / cells:.10f} "
            f"moments={np.round(m, 5).tolist()} dr2={last.get('accuracy', float('nan')):.2e} "
            f"{c.seconds:.0f}s peakRSS={chain.peak_mb():.0f}MB")
    print(line, flush=True)
    occupations = chain.occupations(result)
    print(f"    occupation eigenvalues {occupations} charge {chain.charge(result, system):.8f}",
          flush=True)
    row = dict(tag=tag, beta=beta, cells=cells, signs=signs, kz=kz,
               energy=float(result.total_energy) / cells,
               ewald=float(terms.get("ewald", np.nan)) / cells, moments=m.tolist(),
               converged=bool(result.converged), iterations=int(result.iterations),
               occupations=occupations, seconds=c.seconds, line=line)
    with open(chain.HERE / "m3_collinear_lower.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    del result
