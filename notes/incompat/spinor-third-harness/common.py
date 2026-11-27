"""Shared pieces of the P202 harnesses (the third derivatives of a spinor).

Everything here builds an input from a committed ``tests/data/qe`` file by text
substitution, so that an arm differs from the committed case in the named
keywords only.
"""
import dataclasses
import importlib
import re
import tempfile
from pathlib import Path

import sys

import numpy as np

HERE = Path(__file__).resolve().parent
# The script's own directory is sys.path[0], not the worktree, and the package
# installed in the environment is the main checkout's.
sys.path.insert(0, str(HERE.parents[2]))

import defuqumat  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
assert str(Path(defuqumat.__file__).resolve()).startswith(str(HERE.parents[2])), \
    "not the worktree's package"

import jax.numpy as jnp  # noqa: E402

from defuqumat.io.pwin import read_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf import Calculation, run_scf  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

# The package exports each entry point under its module's name, so by path.
es = importlib.import_module("defuqumat.response.electrostriction")
nl = importlib.import_module("defuqumat.response.nonlinear")
pz = importlib.import_module("defuqumat.response.piezo")
st = importlib.import_module("defuqumat.response.sternheimer")

ROOT = Path(defuqumat.__file__).resolve().parents[1]
CASES, PSEUDO = ROOT / "tests/data/qe", ROOT / "tests/data/pseudo"
import os  # noqa: E402

#: ``S3_THRESHOLD`` and ``S3_TR2`` move the two stops, for the arms that ask
#: whether a gap is the linear solver's.
IDENTITY = {"tr2": float(os.environ.get("S3_TR2", "1e-24")),
            "threshold": float(os.environ.get("S3_THRESHOLD", "1e-12"))}
ROUTES = {"whole": {"memory_mode": "speed"},
          "walk": {"memory_mode": "memory", "k_batch": 1}}


def inputs(case, kmesh=None, swap=None, wedge=False, **overrides):
    """``(system, pseudos)`` of a committed case with keywords overridden.

    ``kmesh`` replaces the automatic grid by an unshifted ``n n n``; ``swap``
    maps pseudopotential file names to others (a scalar dataset for the fully
    relativistic one, say).
    """
    text = (CASES / f"{case}.in").read_text()
    if kmesh:
        text = re.sub(r"(K_POINTS[^\n]*\n)[^\n]*\n",
                      rf"\g<1> {kmesh} {kmesh} {kmesh} 0 0 0\n", text)
    for old, new in (swap or {}).items():
        text = text.replace(old, new)
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as handle:
        handle.write(text)
    parsed = read_pw_input(handle.name)
    # ``wedge``: the crystal's group on, so the k-set is its irreducible wedge.
    parsed.namelists["system"].update(
        {"nosym": not wedge, "noinv": not wedge})
    parsed.namelists["system"].update(overrides)
    system = build_system(parsed)
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file)
                    for s in system.structure.species)
    return system, pseudos


def converged(system, pseudos, route="whole", conv_thr=1e-12, moved=None,
              **scf_options):
    """``(calculation, result)``; ``moved`` maps the fresh calculation to a moved one."""
    calculation = Calculation(system, pseudos, **ROUTES[route])
    if moved is not None:
        calculation = moved(calculation)
    result = run_scf(system, pseudos, calculation=calculation, conv_thr=conv_thr,
                     max_iterations=200, **scf_options)
    assert result.converged, "the SCF did not converge"
    return calculation, result


def relative(ours, reference):
    ours, reference = np.asarray(ours), np.asarray(reference)
    return float(np.abs(ours - reference).max() / np.abs(reference).max())


def as_spinor(result_one, result_spinor, rotation=None):
    """The ``nspin = 1`` ground state written as a spinor ``SCFResult``.

    Band ``2n`` is ``(psi_n, 0)`` and band ``2n + 1`` is ``(0, psi_n)``, the
    eigenvalues doubled, the density and ``becsum`` the scalar run's. So the
    two regimes share one ground state to the last bit, and a difference
    between their responses is the response's, not the SCF's trajectory.
    ``rotation = (a, b)`` turns every spinor by the SU(2) matrix
    ``[[a, b], [-b*, a*]]``, so that no state is pure up or pure down;
    ``rotation = "random"`` turns each Kramers pair at each k-point by its own
    random U(2), which no single spin frame undoes.

    ``result_spinor`` is any result of the spinor calculation; it gives the
    dataclass and the fields that are not states.
    """
    psi = np.asarray(result_one.wavefunctions)
    if psi.ndim == 3:
        psi = psi[None]
    _, nk, nbnd, npwx = psi.shape
    spinors = np.zeros((1, nk, 2 * nbnd, 2 * npwx), dtype=psi.dtype)
    if isinstance(rotation, str) and rotation == "random":
        # One random U(2) per Kramers pair and k-point (rule D4: a band of a
        # degenerate pair is defined up to this), fixed seed.
        rng = np.random.default_rng(20261127)
        raw = (rng.normal(size=(nk, nbnd, 2, 2))
               + 1j * rng.normal(size=(nk, nbnd, 2, 2)))
        turn, _ = np.linalg.qr(raw)
    else:
        a, b = (1.0, 0.0) if rotation is None else rotation
        # (psi, 0) -> (a psi, -b* psi); (0, psi) -> (b psi, a* psi)
        turn = np.broadcast_to(
            np.array([[a, b], [-np.conj(b), np.conj(a)]]), (nk, nbnd, 2, 2))
    # Band ``j`` of the pair is ``(turn[0, j] psi, turn[1, j] psi)``.
    spinors[0, :, 0::2, :npwx] = turn[:, :, 0, 0, None] * psi[0]
    spinors[0, :, 0::2, npwx:] = turn[:, :, 1, 0, None] * psi[0]
    spinors[0, :, 1::2, :npwx] = turn[:, :, 0, 1, None] * psi[0]
    spinors[0, :, 1::2, npwx:] = turn[:, :, 1, 1, None] * psi[0]
    eigenvalues = np.repeat(np.asarray(result_one.eigenvalues).reshape(nk, nbnd),
                            2, axis=-1)
    occupations = np.repeat(
        np.asarray(result_one.occupations).reshape(nk, nbnd), 2, axis=-1) / 2.0
    like = np.asarray(result_spinor.eigenvalues)
    assert like.shape[-1] == 2 * nbnd, (like.shape, nbnd)
    return dataclasses.replace(
        result_spinor,
        wavefunctions=spinors,
        eigenvalues=eigenvalues.reshape(like.shape),
        occupations=occupations.reshape(np.asarray(result_spinor.occupations).shape),
        density=jnp.asarray(result_one.density),
        becsum=result_one.becsum,
    )


def bypass_the_bare_guard():
    """The state of the code before the lift: ``noncollinear=True`` forced."""
    real = st.require_a_sternheimer_regime

    def lifted(calculation, **keywords):
        keywords["noncollinear"] = True
        return real(calculation, **keywords)

    for module in (es, nl, pz):
        module.require_a_sternheimer_regime = lifted
