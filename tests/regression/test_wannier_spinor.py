"""Spinor Wannier functions against ``pw2wannier90.x`` and ``wannier90.x`` (``notes/incompat/wannier-spinor.md``).

Slow: one SCF and one fixed-density solve of a spinor cell on the 4x4x4 mesh per case (about
2.5 minutes for Se, 1.5 for Pt on the workstation), twice for the ``[0,0,-1]`` axis. Written
from the numbers measured on 2026-11-27 and **not run** (the user's rule on slow tests); the
tolerances are about 5x those measured.

The references in ``tests/data/wannier/se-soc`` and ``pt-soc`` are ``pw2wannier90.x``'s ``.amn``
and ``.eig`` and the ``.wout`` of ``wannier90.x`` on its files. With spin-orbit coupling every band
is half of a Kramers pair, so no phase alignment of the bands exists; the comparison is of
``G(k) = A(k)^H A(k)``, invariant under any rotation inside the band set (which cuts no multiplet
on either cell), element by element and complex. The singular values of ``A`` are blind to the
spin convention (measured: they agree to 2.8e-8 with the spins swapped); ``G`` is not.
"""

from pathlib import Path

import numpy as np
import pytest

import defuqumat  # noqa: F401
from defuqumat.units import RY_TO_EV
from defuqumat.wannier import files

pytestmark = [pytest.mark.slow, pytest.mark.regression]

DATA = Path(__file__).resolve().parents[1] / "data" / "wannier"
PSEUDO = Path(__file__).resolve().parents[1] / "data" / "pseudo"

#: The ``.nnkp`` sites (five decimals), which ``pw2wannier90.x`` reads.
SE_SITES = ["f=0.22540,0.00000,0.33333:p", "f=0.00000,0.22540,0.66667:p",
            "f=-0.22540,-0.22540,0.00000:p"]
SE_EXCLUDE = list(range(1, 7)) + list(range(25, 37))
#: ``wannier90.x`` on ``pw2wannier90.x``'s files (``se.wout.gz``, ``pt.wout.gz``).
SE_OMEGA_I = 35.384787480
PT_OMEGA_I = 12.402416708


def _gram(amn):
    return np.einsum("mik,mjk->kij", amn.conj(), amn)


def _swapped(amn):
    nw = amn.shape[1]
    return amn[:, np.arange(nw).reshape(-1, 2)[:, ::-1].reshape(-1), :]


def _wannier(case, seed, projections, num_bands, exclude, **kw):
    from defuqumat import Calculator

    calc = Calculator.from_file(DATA / case / f"{seed}.scf", pseudo_dir=PSEUDO)
    calc.get_scf()
    return calc.get_wannier(18, projections, num_bands=num_bands, exclude_bands=exclude,
                            divisions=(4, 4, 4), symmetry=False, **kw)


@pytest.fixture(scope="module")
def selenium():
    return _wannier("se-soc", "se", SE_SITES, 18, SE_EXCLUDE,
                    engine_options=dict(num_iter=400, conv_tol=1e-10, conv_window=3))


def test_selenium_is_pw2wannier90s(selenium):
    """Measured: G 2.7e-8 (max |G| 0.766), eigenvalues 6.2e-7 eV, Omega_I 3.7e-7 A^2 from our
    engine (6e-8 from wannier90.x on our files); swapping the spins moves G by 1.2e-2."""
    w = selenium
    a_ref = files.read_amn(DATA / "se-soc" / "se.amn.gz", 18, 64, 18)
    e_ref = files.read_eig(DATA / "se-soc" / "se.eig", 18, 64)
    assert w.spinors
    assert np.max(np.abs(w.eigenvalues.T * RY_TO_EV - e_ref)) < 3e-6
    assert np.max(np.abs(_gram(w.amn) - _gram(a_ref))) < 1.5e-7
    # The control: what a wrong ipol does fails by five orders more.
    assert np.max(np.abs(_gram(_swapped(w.amn)) - _gram(a_ref))) > 1e-3
    assert abs(w.spread_terms_angstrom2()["omega_i"] - SE_OMEGA_I) < 2e-6


def test_the_minus_z_axis_is_spin_z_neg():
    """``[0,0,-1]`` puts spin up in the lower component, ``pw2wannier90``'s ``spin_z_neg``."""
    sites = [s + "[0,0,-1]" for s in SE_SITES]
    w = _wannier("se-soc", "se", sites, 18, SE_EXCLUDE, engine_options=dict(num_iter=0))  # the projected functions
    a_ref = files.read_amn(DATA / "se-soc" / "se_mz.amn.gz", 18, 64, 18)
    assert np.max(np.abs(_gram(w.amn) - _gram(a_ref))) < 1.5e-7
    assert np.max(np.abs(_gram(_swapped(w.amn)) - _gram(a_ref))) > 1e-3


def test_ultrasoft_platinum_is_pw2wannier90s():
    """``S`` acts on the two-component trial orbital (``qq_so`` mixes the spins). Measured: G
    2.3e-8 (max |G| 2.03), eigenvalues 1.6e-6 eV, Omega_I 2.7e-8 A^2; the spins swapped move G
    by 0.20."""
    w = _wannier("pt-soc", "pt", ["Pt:s;p;d"], 24, [25, 26, 27, 28, 29, 30],
                 dis_win=(None, 60.0), dis_froz=(None, 19.0),
                 engine_options=dict(num_iter=0, dis_num_iter=400, dis_conv_tol=1e-10))
    a_ref = files.read_amn(DATA / "pt-soc" / "pt.amn.gz", 24, 64, 18)
    e_ref = files.read_eig(DATA / "pt-soc" / "pt.eig", 24, 64)
    assert np.max(np.abs(w.eigenvalues.T * RY_TO_EV - e_ref)) < 1e-5
    assert np.max(np.abs(_gram(w.amn) - _gram(a_ref))) < 1.5e-7
    assert np.max(np.abs(_gram(_swapped(w.amn)) - _gram(a_ref))) > 1e-3
    assert abs(w.spread_terms_angstrom2()["omega_i"] - PT_OMEGA_I) < 2e-6
