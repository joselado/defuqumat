"""Shared pieces of the Stage 5 harness on FeO: the cell of Stage 1.0 in its two magnetic
orders, the a1g seed, the Wannier recipe of Stage 4, and a JSON writer.

The cell is `feo()` of `stage1/feo_common.py` (ultrasoft, U = 4.3 eV on Fe 3d, 30 and 240
Ry, Gaussian smearing 0.01 Ry), with `order='fm'` turning Fe2 up and `noinv=True` adding
`noinv` for the chi0 route (which needs the whole grid).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "stage1"))
from feo_common import A, PSEUDO, load_orbitals, seed_ns  # noqa: E402,F401

from defuqumat import Calculator  # noqa: E402
from defuqumat.units import RY_TO_EV  # noqa: E402

LAT = np.array([[0.5, 0.5, 1.0], [0.5, 1.0, 0.5], [1.0, 0.5, 0.5]])
FE = (2, 3)


def feo(kmesh=(4, 4, 4), nosym=False, noinv=False, order="af", conv_thr=1e-9):
    second = -0.5 if order == "af" else 0.5
    system = {"starting_magnetization(1)": 0.0, "starting_magnetization(2)": 0.5,
              "starting_magnetization(3)": second,
              "hubbard_occ(2,1)": 6.0, "hubbard_occ(3,1)": 6.0}
    if nosym:
        system["nosym"] = True
    if noinv:
        system["noinv"] = True
    return Calculator.from_keywords(
        lattice=A * LAT,
        atoms=[("O", (0.25, 0.25, 0.25)), ("O", (0.75, 0.75, 0.75)),
               ("Fe1", (0, 0, 0)), ("Fe2", (0.5, 0.5, 0.5))],
        pseudos={"O": "O.pz-rrkjus.UPF", "Fe1": "Fe.pz-nd-rrkjus.UPF",
                 "Fe2": "Fe.pz-nd-rrkjus.UPF"}, pseudo_dir=PSEUDO,
        ecut=30.0 * RY_TO_EV, ecutrho=240.0 * RY_TO_EV, kmesh=tuple(kmesh), nbands=20,
        smearing=0.01 * RY_TO_EV, spin="collinear",
        hubbard={"U": {"Fe1-3d": 4.3, "Fe2-3d": 4.3}},
        qe={"system": system,
            "electrons": {"mixing_mode": "plain", "mixing_beta": 0.3, "conv_thr": conv_thr}})


def nearest(f):
    """The lattice image of crystal position ``f`` nearest the origin (cartesian)."""
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    images = np.asarray(f) + shifts
    return images[np.argmin(np.linalg.norm(images @ LAT, axis=1))]


def projections(fe_s=True, near=False):
    """The recipe of Stage 4 after its review: Fe1, Fe2 (s and d), O (p), the sites as
    given, with ``guiding_centres=True`` (RECIPE_OPTIONS). ``near=True`` puts every site at
    its image nearest the origin instead (the first recipe)."""
    if not near:
        return ["Fe1:s;d" if fe_s else "Fe1:d", "Fe2:s;d" if fe_s else "Fe2:d", "O:p"]
    sites = [((0.0,) * 3, "s;d" if fe_s else "d"), ((0.5,) * 3, "s;d" if fe_s else "d"),
             ((0.25,) * 3, "p"), ((0.75,) * 3, "p")]
    return ["f=" + ",".join(f"{x:g}" for x in nearest(s)) + ":" + o for s, o in sites]


#: projection only, with the guiding centres of the review of Stage 4
RECIPE_OPTIONS = dict(num_iter=0, dis_num_iter=0, guiding_centres=True)


def seeded(kmesh, state="b", nosym=False, noinv=False, order="af"):
    """(calculator, seed): the calculator under the seed's group (or nosym) and the seed."""
    orb = load_orbitals()
    vector = {"b": orb["a1g"], "c": orb["egp"]}[state]
    base = feo(kmesh=kmesh, nosym=nosym, noinv=noinv, order=order)
    seed = seed_ns(base, vector)
    calc = base if nosym else base.with_seed_group(seed, 1e-6)
    return calc, seed


def dump(path, obj):
    def default(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        if isinstance(x, complex):
            return [x.real, x.imag]
        raise TypeError(type(x))
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=default)
