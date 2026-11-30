"""Measurement 3, the collinear side: the chain at nspin = 2 in the primitive and
the doubled cell, the commensurate points of the spiral.

    python3 m3_collinear.py

The primitive cell (``1 1 4``) at A up B up and A up B down is the spiral at
q = 0, phi = 0 and 180. The doubled cell (``1 1 2``) at (+,+,-,-) and (+,-,-,+)
is q = 1/2 at the per-cell angle 0 and 180, meaning the turning-frame angle
76.15 and 256.15 degrees. The primitive A up B up on a shifted ``1 1 4 0 0 1``
grid measures what a different k-set does to one state, the scale of the
q = 1/4 points, whose spinor components sit on the shifted set. One JSON line
per cell, energies per primitive cell, to ``m3_collinear.jsonl``.
"""

import json
import warnings

import numpy as np

import chain
from defuqumat.scf import run_scf

warnings.simplefilter("ignore")

CASES = [
    ("prim ++", 1, (1, 1), 4, False),
    ("prim +-", 1, (1, -1), 4, False),
    ("double ++--", 2, (1, 1, -1, -1), 2, False),
    ("double +--+", 2, (1, -1, -1, 1), 2, False),
    ("prim ++ shifted", 1, (1, 1), 4, True),
]
for tag, cells, signs, kz, shifted in CASES:
    text = chain.collinear_text(cells, signs, kz)
    if shifted:
        text = text.replace(f" 1 1 {kz} 0 0 0\n", f" 1 1 {kz} 0 0 1\n")
        assert "0 0 1\n" in text
    system, pseudos = chain.build(text)
    with chain.Clock() as c:
        result = run_scf(system, pseudos, conv_thr=1e-10, max_iterations=200)
    terms = result.energy_terms or {}
    m = np.asarray(result.site_moments, dtype=float).reshape(-1)
    line = (f"[{tag}] converged={result.converged} it={result.iterations} "
            f"E/cell={result.total_energy / cells:.10f} "
            f"(E-Eewald)/cell={(result.total_energy - terms.get('ewald', 0.0)) / cells:.10f} "
            f"moments={np.round(m, 5).tolist()} {c.seconds:.0f}s peakRSS={chain.peak_mb():.0f}MB")
    print(line, flush=True)
    record = dict(tag=tag, cells=cells, signs=signs, kz=kz, shifted=shifted,
                  energy=float(result.total_energy) / cells,
                  ewald=float(terms.get("ewald", np.nan)) / cells,
                  moments=m.tolist(), converged=bool(result.converged),
                  iterations=int(result.iterations), seconds=c.seconds, line=line)
    with open(chain.HERE / "m3_collinear.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")
