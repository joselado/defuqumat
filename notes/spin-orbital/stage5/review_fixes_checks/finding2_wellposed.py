"""A basis under ``exclude_bands`` that the imaginary-part bound accepts, for the test of
finding 2 (the review of the fixes of Stage 5, 2026-11-30).

Held silicon of ``tests/unit/test_exchange_workflow.py``, the four valence bands excluded,
bands 5 to 14 (the cuts 4|5 and 14|15 are open at every mesh point), eight sp3 functions by
projection, with a frozen window up to E_F + 3.5 eV, so that the model's bands that
``eta_2`` weighs are the kept bands on the mesh. ``MAX_IMAGINARY`` is not touched. The
script prints ``eta_2`` with the columns of the fix and with the old offset.

Run from the worktree root:
    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage5/review_fixes_checks/finding2_wellposed.py
"""

import sys
from pathlib import Path

import numpy as np

import defuqumat

print("defuqumat from", defuqumat.__file__)
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tests" / "unit"))

import defuqumat.workflows.exchange as flow  # noqa: E402
from defuqumat.units import RY_TO_EV  # noqa: E402
from defuqumat.wannier.interpolation import band_distance  # noqa: E402
from test_exchange_workflow import PROJECTIONS, _OPEN, _silicon  # noqa: E402

calc = _silicon({"starting_magnetization(1)": 0.5, "tot_magnetization": 0.4})
result = calc.get_scf(conv_thr=1e-11)
assert result.converged
level = float(result.fermi_energy_up)
ef = level * RY_TO_EV
print(f"E_F (up) = {ef:.4f} eV; MAX_IMAGINARY = {flow.MAX_IMAGINARY}")

for froz in (ef + 3.5, None):
    kw = {} if froz is None else dict(dis_froz=(None, froz))
    sets = [calc.get_wannier(8, PROJECTIONS, spin=s, num_bands=10, exclude_bands=(1, 2, 3, 4),
                             keep_states=True, symmetry=False,
                             engine_options=dict(num_iter=0, dis_num_iter=0), **kw)
            for s in (0, 1)]
    up, down = sets
    print(f"\nfrozen window up to {froz}: excluded {up.excluded_bands}, solved "
          f"{up.solved_bands}, num_bands {up.num_bands}")
    from defuqumat.system.kpoints import KPoints
    from defuqumat.workflows.nscf import fixed_density_bands

    points = np.asarray(up.kpoints, dtype=float)
    kpoints = KPoints.from_crystal(points, np.full(len(points), 1.0 / len(points)),
                                   calc.system.cell, precision=calc.system.kpoints.precision)
    _, _, energies = fixed_density_bands(calc.system, calc.pseudos, result.density,
                                         kpoints=kpoints, nbnd=18, conv_thr=1e-10)
    direct = np.asarray(energies, dtype=float)
    try:
        r = flow.exchange_from_wannier(up, down, fermi_energy=level, degauss=calc.system.degauss,
                                       smearing=calc.system.smearing,
                                       direct_bands=(points, direct), max_band_distance=1e-3,
                                       sites=[0, 1], **_OPEN)
    except flow.ExchangeBasisError as error:
        print("  refused:", str(error)[:300])
        continue
    scale = np.abs(r.couplings).max()
    print(f"  eta_2 = {r.band_distance} eV, occupied mismatch {r.occupied_mismatch:.1e} Ry, "
          f"max |Im J| / max |J| = {r.imaginary / scale:.2e}")
    for spin, w in ((0, up), (1, down)):
        interp = w.bands(points) * RY_TO_EV
        old = direct[spin][:, 1:1 + w.num_wann] * RY_TO_EV          # the old offset, 1
        new = direct[spin][:, 4:4 + w.num_wann] * RY_TO_EV
        print(f"  spin {spin}: eta_2 with the old columns (bands 2 to 9) "
              f"{band_distance(old, interp, ef, nu=2.0)[0]:.4f} eV, with bands 5 to 12 "
              f"{band_distance(new, interp, ef, nu=2.0)[0]:.2e} eV")
