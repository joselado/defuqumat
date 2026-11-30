"""The SCF-level checks of Stage 1 (``plans/spin-orbital-model.md`` 1c, 1d), as functions.

Shared by the slow test ``test_orbital_seed_scf.py`` and by the script that
measured the numbers on D22 (``notes/spin-orbital/stage1/code_checks/``), so the
bounds of the test are the measured numbers of this code and not a second copy
of it. The cell is FeO of the guide at 2x2x2, the state is the ordered state (c)
of the Stage 1.0 record (``notes/spin-orbital/stage1/FEO-MEASUREMENT.md``): the
minority electron of both irons in ``a`` of the t2g-derived doublet,
``(2xy - yz - zx)/sqrt6``.

Three runs:

* ``c``: that seed under ``nosym``, which the record measured at
  -174.533636707 Ry in 27 iterations;
* ``c3``: the image of the seed under the threefold rotation about [111],
  built by the cyclic permutation ``psi(x, y, z) -> psi(y, z, x)`` of the
  Cartesian d functions, so that it shares no D matrix with ``O_g``, also under
  ``nosym``;
* ``kept``: the seed of ``c`` on the calculator whose group keeps it
  (``Calculator.with_seed_group``), four operations of the twelve.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PSEUDO = ROOT / "tests" / "data" / "pseudo"
FEO = (ROOT / "docs" / "figures" / "dft-plus-u_feo" / "feo.in").read_text()
CUBIC = np.diag([1.0, 0.0, 0.0, 1.0, 0.0])
FE = (2, 3)
#: The code's l = 2 harmonics against the Cartesian functions (z2, xz, yz, x2-y2, xy).
SIGNS = np.array([1.0, -1.0, -1.0, 1.0, 1.0])
#: The threefold rotation counterclockwise about [111], on column vectors: x -> y -> z -> x.
C3 = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
RECORD_C = -174.533636707


def calculators():
    """``(nosym, symmetric)`` calculators of FeO of the guide."""
    from defuqumat import Calculator

    nosym = Calculator.from_text(FEO.replace("nspin=2,", "nspin=2, nosym=.true.,"),
                                 PSEUDO, announce=False)
    symmetric = Calculator.from_text(FEO, PSEUDO, announce=False)
    return nosym, symmetric


def basis_of(calculator):
    from defuqumat.hubbard.orbitals import OrbitalBasis

    return OrbitalBasis.build(calculator.system, {2: 2, 3: 2}, {2: CUBIC, 3: CUBIC})


def seed_vector(basis, image: bool = False) -> np.ndarray:
    """``a`` of the t2g-derived doublet, or its image under the threefold rotation."""
    from defuqumat.hubbard.orbitals import doublet_seed

    t2g = basis.doublets(2)[0]
    v = np.real(doublet_seed(basis, 2, t2g, 0.0))
    if not image:
        return v
    cart = SIGNS * v                         # (z2, xz, yz, x2-y2, xy)
    if abs(cart[0]) > 1e-12 or abs(cart[3]) > 1e-12:
        raise ValueError("the permutation below is written for a t2g orbital")
    z2, xz, yz, x2y2, xy = cart
    # psi(x, y, z) -> psi(y, z, x): xy -> yz, yz -> zx, zx -> xy.
    moved = np.array([0.0, yz, xy, 0.0, xz])
    return SIGNS * moved


def seed_ns(calculation, vector):
    from defuqumat.hubbard.occupations import seed_occupations
    from defuqumat.hubbard.orbitals import complete_orbitals

    orbitals = complete_orbitals(vector)
    return np.asarray(seed_occupations(
        calculation, {atom: ([1.0] * 5, [1.0, 0.0, 0.0, 0.0, 0.0], orbitals) for atom in FE}))


def run(kind: str, out: Path | None = None, start_ns=None) -> dict:
    """One run; returns (and saves) its energy, ``ns`` and counts.

    ``kind`` is one of the three above, or:

    * ``full``: the seed of ``c`` under the twelve operations, which do not keep
      it, so ``run_scf`` warns and the first iteration averages the order away;
    * ``warm``: ``nosym`` from the converged ``ns`` of ``c`` (``start_ns``), the
      mixing loop, which should stay (1e);
    * ``warm-newton``: the same with the Newton-Krylov solver (40 steps), which
      from the raw seed of ``c`` walked to the state (d) of the record.
    """
    import warnings

    nosym, symmetric = calculators()
    basis = basis_of(nosym)
    start = time.time()
    options = {}
    if kind == "kept":
        seed = seed_ns(symmetric.calculation, seed_vector(basis))
        calc = symmetric.with_seed_group(seed)
        seed = seed_ns(calc.calculation, seed_vector(basis))
    elif kind == "full":
        calc = symmetric
        seed = seed_ns(calc.calculation, seed_vector(basis))
    elif kind in ("warm", "warm-newton"):
        calc = nosym
        seed = np.asarray(start_ns)
        if kind == "warm-newton":
            options = {"scf_solver": "newton-krylov",
                       "scf_solver_options": {"max_iterations": 40}}
    else:
        calc = nosym
        seed = seed_ns(calc.calculation, seed_vector(basis, image=(kind == "c3")))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = calc.get_scf(starting_ns=seed, **options)
    warned = any("with_seed_group" in str(w.message) for w in caught)
    data = {
        "energy": float(result.total_energy), "ns": np.asarray(result.ns),
        "seed": seed, "iterations": int(result.iterations),
        "converged": bool(result.converged),
        "nsym": int(calc.calculation.symmetries.nsym if calc.calculation.use_symmetry else 1),
        "nk": int(calc.system.kpoints.nk), "seconds": time.time() - start,
        "distance": np.array([result.ns_distance_from_start[a] for a in FE]),
        "warned": warned,
    }
    if out is not None:
        np.savez(out, **data)
    return data


def compare(c: dict, c3: dict, kept: dict, full: dict | None = None) -> dict:
    """The numbers the slow test asserts, from the three runs."""
    from defuqumat.hubbard.occupations import build_ns_symmetry
    from defuqumat.hubbard.orbitals import broken_symmetry, orbital_order

    nosym, symmetric = calculators()
    basis = basis_of(nosym)
    calculation = nosym.calculation
    setup = calculation.hubbard
    t2g = basis.doublets(2)[0]
    s = next(i for i, r in enumerate(basis.rotations) if np.abs(r - C3).max() < 1e-8)
    group = nosym.system.symmetry_group(parent=True)
    images = np.asarray(build_ns_symmetry(setup, nosym.system.cell, nosym.system.structure,
                                          group).images(c["ns"]))
    order_c = orbital_order(c["ns"], setup, basis)
    order_c3 = orbital_order(c3["ns"], setup, basis)
    law, theta = [], []
    for atom in FE:
        for channel in ("majority", "minority"):
            t0 = np.array(order_c[atom][channel].tau[t2g])
            t1 = np.array(order_c3[atom][channel].tau[t2g])
            law.append(float(np.abs(t1 - basis.transform_tau(t0, s, atom, t2g)).max()))
        theta.append((order_c[atom]["minority"].theta[t2g],
                      order_c3[atom]["minority"].theta[t2g]))
    child = symmetric.with_seed_group(seed_ns(symmetric.calculation, seed_vector(basis)))
    residual, verdict = broken_symmetry(child.calculation, c["ns"])
    synthetic, synthetic_verdict = broken_symmetry(child.calculation, images[s])
    det, alpha = basis.turn(s, 2, t2g)
    return {
        "E_c": c["energy"], "E_c3": c3["energy"], "E_kept": kept["energy"],
        "record_gap": abs(c["energy"] - RECORD_C),
        "dE_c3": abs(c3["energy"] - c["energy"]),
        "dE_kept": kept["energy"] - c["energy"],
        "turn": (det, float(np.degrees(alpha))),
        "theta": theta,
        "law": max(law),
        "ns_image": float(np.abs(c3["ns"] - images[s]).max()),
        "ns_kept": float(np.abs(kept["ns"] - c["ns"]).max()),
        "residual_nosym_under_kept": residual, "verdict": verdict,
        "synthetic_residual": synthetic, "synthetic_verdict": synthetic_verdict,
        "nsym_kept": kept["nsym"], "nk": (c["nk"], kept["nk"]),
        "iterations": (c["iterations"], c3["iterations"], kept["iterations"]),
        "converged": (c["converged"], c3["converged"], kept["converged"]),
        "distance": (tuple(c["distance"]), tuple(c3["distance"]), tuple(kept["distance"])),
        "warned": (bool(c["warned"]), bool(c3["warned"]), bool(kept["warned"])),
        "full": None if full is None else {
            "warned": bool(full["warned"]), "E": float(full["energy"]),
            "nsym": int(full["nsym"]), "converged": bool(full["converged"]),
            "tau_t2g": order_summary(full)},
    }


def load(path) -> dict:
    with np.load(path) as handle:
        return {k: handle[k] for k in handle.files}


def order_summary(data: dict) -> dict:
    """The minority t2g pseudospin and the a1g to eg' element of each iron, in this basis."""
    from defuqumat.hubbard.orbitals import orbital_order

    nosym, _ = calculators()
    basis = basis_of(nosym)
    t2g = basis.doublets(2)[0]
    a1g = next(k for k, m in enumerate(basis.multiplets[2]) if m.dimension == 1)
    order = orbital_order(data["ns"], nosym.calculation.hubbard, basis)
    return {atom: (tuple(round(x, 4) for x in order[atom]["minority"].tau[t2g]),
                   round(float(order[atom]["minority"].blocks[(t2g, a1g)][0, 0]), 4))
            for atom in FE}
