"""FeO 1x1x1 (the guide's feo.in) at shifts of 0.02 and 0.05 eV and the default conv_thr (1e-10).

Measures what the review's shift paragraph estimated: the bare slope and its cubic
extrapolation, the screened slope and its scatter, and U, beside the author's runs at
(0.05, 0.1) eV and 1e-10 and at (0.01, 0.02) eV and 1e-12.
"""
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator
from defuqumat.workflows.hubbard_u import hubbard_matrix

root = Path(defuqumat.__file__).resolve().parents[1]
calc = Calculator.from_file(root / "docs" / "figures" / "dft-plus-u_feo" / "feo.in",
                            pseudo_dir=root / "tests" / "data" / "pseudo")
r = calc.get_hubbard_u(supercell=(1, 1, 1), alphas=(-0.05, -0.02, 0.02, 0.05))
print(r.summary())
a = list(np.round(r.alphas, 6))
d = {x: (r.bare[:, a.index(x)] - r.bare[:, a.index(-x)]) / (2 * x) for x in (0.02, 0.05)}
ds = {x: (r.screened[:, a.index(x)] - r.screened[:, a.index(-x)]) / (2 * x) for x in (0.02, 0.05)}
w1, w2 = 0.02**2, 0.05**2
chi0 = (w2 * d[0.02] - w1 * d[0.05]) / (w2 - w1)
print("bare secants", np.round(d[0.02][0], 5).tolist(), np.round(d[0.05][0], 5).tolist(),
      "extrapolated", np.round(chi0[0], 5).tolist(), "least squares", np.round(r.bare_slopes[0], 5).tolist())
print("screened secants", np.round(ds[0.02][0], 5).tolist(), np.round(ds[0.05][0], 5).tolist(),
      "least squares", np.round(r.screened_slopes[0], 5).tolist())
m0 = r._matrix(chi0)[0]
for background in ("neutral", "no"):
    print(background, "least squares", {k: round(v, 4) for k, v in r.u(background).items()},
          "extrapolated bare", np.round(np.diag(hubbard_matrix(m0, r.chi, background))[:2], 4).tolist())
print("the author's: (0.05, 0.1) 2.2310 / 3.3307; (0.01, 0.02) at 1e-12 2.2368 / 3.3401", flush=True)
