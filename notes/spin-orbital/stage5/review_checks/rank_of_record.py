"""The rank of the projection (``WannierFunctions.projection_rank``) of the Wannier runs of
record of Stage 5, to set ``MIN_PROJECTION_RANK`` below them (the read of the fixes,
finding 1, 2026-12-01).

    rank_of_record.py b_af | c_af | b_fm | chi0_k2 | ni_k8

FeO by the recipe of ``runs/feo5.py`` and ``runs/run_bond.py`` (4x4x4 under the seed's
group, or 2x2x2 under nosym and noinv for the chi0 fixture), nickel by ``runs/run_metal.py``.
Prints, per channel, the smallest ``s_min/s_max`` over the mesh and its point.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "runs"))
import defuqumat  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat.units import RY_TO_EV  # noqa: E402

case = sys.argv[1]


def report(name, w):
    print(f"{case} {name}: projection_rank {w.projection_rank:.3e} at k "
          f"{np.round(w.kpoints[w.projection_rank_point], 4).tolist()} "
          f"(disentangled {w.disentangled})", flush=True)


if case == "ni_k8":
    from defuqumat import Calculator
    from defuqumat.units import BOHR_TO_ANGSTROM
    from feo5 import PSEUDO

    calc = Calculator.from_keywords(
        lattice="fcc", a=6.48 * BOHR_TO_ANGSTROM, atoms=[("Ni", (0, 0, 0))],
        pseudos={"Ni": "Ni.pz-nd-rrkjus.UPF"}, pseudo_dir=PSEUDO,
        ecut=24.0 * RY_TO_EV, ecutrho=288.0 * RY_TO_EV, kmesh=(8, 8, 8), spin="collinear",
        smearing=0.02 * RY_TO_EV, smearing_type="marzari-vanderbilt", nbands=16, announce=False,
        qe={"system": {"starting_magnetization(1)": 0.7}, "electrons": {"conv_thr": 1e-10}})
    scf = calc.get_scf()
    ef = float(scf.fermi_energy) * RY_TO_EV
    options = dict(num_bands=16, dis_froz=(ef - 20.0, ef + 2.0), symmetry=False,
                   engine_options=dict(num_iter=0, dis_num_iter=0))
    for s in (0, 1):
        report(f"spin {s}", calc.get_wannier(9, ["Ni:s;p;d"], spin=s, **options))
else:
    from feo5 import RECIPE_OPTIONS, projections, seeded

    if case == "chi0_k2":
        calc, seed = seeded((2, 2, 2), state="b", nosym=True, noinv=True)
    else:
        state, order = case.split("_")
        calc, seed = seeded((4, 4, 4), state=state, order=order)
    scf = calc.get_scf(starting_ns=seed, max_iterations=300)
    assert scf.converged
    ef = float(scf.fermi_energy) * RY_TO_EV
    options = dict(num_bands=24, dis_win=(ef - 15.0, None), dis_froz=(ef - 15.0, ef + 2.0),
                   engine_options=dict(RECIPE_OPTIONS))
    for s in (0, 1):
        report(f"spin {s}", calc.get_wannier(18, projections(True), spin=s, **options))
print("done", flush=True)
