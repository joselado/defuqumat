"""Second read, probe 3: the DOS trace of a spiral on its spin space group's wedge against the
whole grid, from the dense spectrum (no KPM recursion), planar and conical zigzag."""
import sys
import time
import warnings
from pathlib import Path

import jax
import numpy as np

import defuqumat

print("defuqumat:", defuqumat.__file__)
ROOT = Path(defuqumat.__file__).resolve().parents[1] / "tests"
sys.path.insert(0, str(ROOT / "unit"))
import test_kpm_spiral as fast  # noqa: E402
from test_spiral_symmetry import ZIGZAG, _nosym  # noqa: E402

from defuqumat.kpm.dos import kpm_moments  # noqa: E402
from defuqumat.system.kpoints import is_reduced  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402

ECUT = sys.argv[1] if len(sys.argv) > 1 else "5.0"
for label, swap in (("planar", ()), ("conical 60", (("angle1(1) = 90.0", "angle1(1) = 60.0"),))):
    text = ZIGZAG.replace("ecutwfc = 25.0", f"ecutwfc = {ECUT}").replace(" 3 3 4 0 0 0", " 3 3 4 0 0 0")
    for old, new in swap:
        assert old in text
        text = text.replace(old, new)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wedge, whole = fast._from_text(text), fast._from_text(_nosym(text))
    print(f"== {label}: wedge nk {wedge.system.kpoints.nk} reduced {is_reduced(wedge.system.kpoints)}"
          f" nsym {wedge.system.symmetry_group().nsym}, whole nk {whole.system.kpoints.nk},"
          f" grids {wedge.basis.dense.grid} {whole.basis.dense.grid}, npwx {wedge.basis.planewaves.npwx}")
    density = whole.starting_density()
    if wedge.basis.dense.grid != whole.basis.dense.grid:
        print("   the two FFT boxes differ; skipped")
        continue
    dw = wedge.starting_density()
    print("   starting densities differ by", float(np.max(np.abs(np.asarray(dw) - np.asarray(density)))))
    (hw,) = fixed_density_hamiltonians(wedge, density)
    (hz,) = fixed_density_hamiltonians(whole, density)
    sw, sz = fast._dense(wedge, hw), fast._dense(whole, hz)
    low = min(e[0] for e, _ in sw + sz)
    high = max(e[-1] for e, _ in sw + sz)
    centre, half, n = 0.5 * (low + high), 0.51 * (high - low), 24
    ww, wz = np.asarray(wedge.system.kpoints.weights), np.asarray(whole.system.kpoints.weights)
    a = fast._trace_reference(sw, ww, centre, half, n)
    b = fast._trace_reference(sz, wz, centre, half, n)
    flat = np.full(len(ww), ww.sum() / len(ww))
    c = fast._trace_reference(sw, flat, centre, half, n)
    print(f"   mu_0 {b[0]:.3f}; wedge - whole (dense spectra) {np.max(np.abs(a - b)):.3e};"
          f" arm equal weights {np.max(np.abs(c - b)):.3e}")
    # the route itself on the wedge, exact trace
    got = kpm_moments((hw,), ww, centre, half, n, trace="exact", k_batch=1)[0, 0]
    print(f"   route exact moments on the wedge - whole grid dense {np.max(np.abs(got - b)):.3e}"
          f"   ({time.time() - t0:.0f} s)", flush=True)
    jax.clear_caches()
