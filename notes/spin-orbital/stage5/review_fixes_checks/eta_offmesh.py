"""Does ``eta_2`` off the mesh refuse a basis whose projection lacks rank (the review of the
fixes of Stage 5, 2026-11-30)? And is the held moment of finding 2 reachable through the
guard of the facade?

Held silicon of ``tests/unit/test_exchange_workflow.py``. Bands 5 to 12 with eight sp3
functions (the basis of the test of finding 2), and the control, bands 1 to 8. The direct
bands are taken at 12 random points, as ``run_exchange`` takes them (seed 7), and the bound
is the default 0.03 eV. ``MAX_IMAGINARY`` is lifted so that ``eta_2`` is what answers.

Run from the worktree root:
    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage5/review_fixes_checks/eta_offmesh.py
"""

import sys
from pathlib import Path

import numpy as np

import defuqumat

print("defuqumat from", defuqumat.__file__)
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tests" / "unit"))

import defuqumat.workflows.exchange as flow  # noqa: E402
from defuqumat.system.kpoints import KPoints  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_bands  # noqa: E402
from test_exchange_workflow import PROJECTIONS, PSEUDO, _OPEN, _silicon  # noqa: E402

# 1. the guard of the facade on fixed occupations with a held moment (no SCF)
try:
    from defuqumat import Calculator

    fixed = Calculator.from_keywords(
        lattice="fcc", a=5.398, pseudos={"Si": "Si.pz-vbc.UPF"},
        atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))], pseudo_dir=PSEUDO,
        ecut=163.3, kmesh=(2, 2, 2), spin="collinear", nbands=12, announce=False,
        qe={"system": {"nosym": True, "occupations": "fixed", "tot_magnetization": 2.0,
                       "starting_magnetization(1)": 0.5}})
    system = fixed.system
    print(f"fixed occupations: occupations = {system.occupations!r}, tot_magnetization = "
          f"{system.tot_magnetization}, two_fermi_energies = {system.two_fermi_energies}")
    flow.require_an_exchange_regime(fixed.calculation, PROJECTIONS)
    print("   the guard of get_exchange PASSES it: _gap_middle is reachable with a held moment")
except Exception as error:      # noqa: BLE001
    print(f"   {type(error).__name__}: {str(error)[:200]}")

# 2. eta_2 off the mesh
flow.MAX_IMAGINARY = np.inf
calc = _silicon({"starting_magnetization(1)": 0.5, "tot_magnetization": 0.4})
result = calc.get_scf(conv_thr=1e-11)
assert result.converged
level = float(result.fermi_energy_up)
points = np.random.default_rng(7).random((12, 3))
kpoints = KPoints.from_crystal(points, np.full(len(points), 1.0 / len(points)),
                               calc.system.cell, precision=calc.system.kpoints.precision)
_, _, energies = fixed_density_bands(calc.system, calc.pseudos, result.density,
                                     kpoints=kpoints, nbnd=16, conv_thr=1e-10)
direct = (points, np.asarray(energies, dtype=float))
for name, kw in (("bands 1 to 8 (control)", {}),
                 ("bands 5 to 12 (the test of finding 2)", dict(exclude_bands=(1, 2, 3, 4)))):
    sets = [calc.get_wannier(8, PROJECTIONS, spin=s, num_bands=8, keep_states=True,
                             symmetry=False, engine_options=dict(num_iter=0), **kw)
            for s in (0, 1)]
    for bound in (flow.MAX_BAND_DISTANCE, np.inf):
        try:
            r = flow.exchange_from_wannier(*sets, fermi_energy=level,
                                           degauss=calc.system.degauss,
                                           smearing=calc.system.smearing, direct_bands=direct,
                                           max_band_distance=bound, sites=[0, 1], **_OPEN)
            print(f"{name}, bound {bound}: eta_2 = {np.round(r.band_distance, 4).tolist()} eV, "
                  f"max |Im J| / max |J| = {r.imaginary / np.abs(r.couplings).max():.1e}")
            break
        except flow.ExchangeBasisError as error:
            print(f"{name}, bound {bound}: REFUSED: {str(error)[:170]}")
