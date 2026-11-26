"""A response summed over a symmetry-reduced k-set, completed by its group.

Each test is one identity with no external reference: the same converged
density, the response evaluated on the run's own wedge (completed by
:class:`~defuqumat.system.wedge.WedgeGroup`) and on the whole unshifted grid
passed as ``kpoints=``, which is closed under the point group. Same
Hamiltonian, same FFT grid, only the k-sum differs, so what is left is the
fixed-density solve's threshold.

Two traps decide the setup, and both were measured before the bounds were set:

* **the band count is cut in a real gap.** A cut inside a degenerate multiplet
  keeps a subspace that is not covariant under the group, so the wedge then
  differs from the whole grid by the cut and not by the sum: on silicon at
  ``nbnd = 16`` (cut gap 1.4e-14 Ry) the body of ``chi_0`` was 3.2e-4 apart,
  at ``nbnd = 20`` (5.6e-2 Ry) 3.6e-9;
* **the SCF keeps its symmetry.** A ``nosym`` reference would move the FFT grid
  off the factors the fractional translations need, which the shift-current
  refusal measured at three to four orders on silicon's inversion-forbidden
  tensor.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat.io.pwin import read_pw_input
from defuqumat.pseudo.upf import read_upf
from defuqumat.scf.driver import run_scf
from defuqumat.system.builder import build_system
from defuqumat.system.kpoints import KPoints

pytestmark = pytest.mark.slow

CASES = Path(__file__).resolve().parents[1] / "data" / "qe"
PSEUDO = Path(__file__).resolve().parents[1] / "data" / "pseudo"


@pytest.fixture(autouse=True)
def _drop_compiled_code():
    """``CLAUDE.md``'s bound on a file that runs several cells."""
    yield
    jax.clear_caches()


@lru_cache(maxsize=2)
def converged(name: str):
    """The SCF of a committed input, symmetry on. ``maxsize=2``."""
    system = build_system(read_pw_input(CASES / name))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return system, pseudos, run_scf(system, pseudos, conv_thr=1.0e-11)


def full_mesh(system, n: int) -> KPoints:
    """The whole unshifted ``n x n x n`` grid -- closed under the point group."""
    axis = np.arange(n) / n
    points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    return KPoints.from_crystal(
        points, np.full(len(points), 1.0 / len(points)), system.cell,
        precision=system.kpoints.precision,
    )


def relative(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def _chi0(system, pseudos, density, kpoints, nbnd):
    from defuqumat.tddft.chi0 import independent_response
    from defuqumat.workflows.nscf import fixed_density_states

    calculation, _, eigenvalues, wavefunctions = fixed_density_states(
        system, pseudos, density, kpoints, nbnd=nbnd, conv_thr=1.0e-10)
    potential = calculation.potential(jnp.asarray(density))
    return np.asarray(independent_response(
        calculation, wavefunctions, eigenvalues, potential.v_scf,
        np.linspace(0.0, 1.0, 21), ecut_response=4.0, broadening=0.02).x)


def test_chi0_on_a_wedge_is_the_whole_grid_s():
    """``chi_0(G, G')`` with both labels rotated at once (``PLAN`` I42).

    Silicon, ``si-epsilon-unshifted.in``: 8 of 64 points, ``Oh`` with its
    fractional translations and time reversal. Measured on D22: 2.1e-10 of
    ``max|x|`` over the whole matrix (head 2.1e-10, wings 2.4e-9, body
    3.6e-9), against 0.73 for the uncompleted wedge sum.
    """
    system, pseudos, scf = converged("si-epsilon-unshifted.in")
    assert system.kpoints.nk == 8
    wedge = _chi0(system, pseudos, scf.density, None, 20)
    whole = _chi0(system, pseudos, scf.density, full_mesh(system, 4), 20)
    assert relative(wedge, whole) < 1.0e-8


def test_optics_on_a_wedge_is_the_whole_grid_s():
    """``sigma^ab``, the shift current and SHG on a wedge (``PLAN`` I40, I41).

    AlAs, ``alas-raman-wedge.in``: 8 of 64 points, ``Td`` with time reversal,
    48 operations. ``nbnd = 14`` cuts a 6.7e-2 Ry gap at every point of the
    whole grid. Measured on D22, relative to the largest component of the
    whole grid's tensor: ``sigma`` 2.8e-10, the shift current 2.1e-9, SHG
    1.4e-8; the uncompleted wedge sums were 1.1, 0.96 and 2.5 off, and the
    same cell with ``noinv`` (``Td`` alone, 10 points) read 1.8e-10, 2.8e-9
    and 1.4e-8.
    """
    from defuqumat.workflows.conductivity import run_conductivity
    from defuqumat.workflows.photocurrent import run_shift_current
    from defuqumat.workflows.shg import run_shg

    system, pseudos, scf = converged("alas-raman-wedge.in")
    assert system.kpoints.nk == 8
    whole_k = full_mesh(system, 4)
    runs = {
        "sigma": lambda **k: run_conductivity(
            system, pseudos, scf.density, nbnd=14, nw=60, window=1.2,
            broadening=0.02, **k).sigma,
        "shift": lambda **k: run_shift_current(
            system, pseudos, scf.density, nbnd=14, window=0.9, nw=90,
            broadening=0.02, **k).sigma,
        "shg": lambda **k: run_shg(
            system, pseudos, scf.density, nbnd=14, window=0.6, nw=120, **k).chi,
    }
    for name, run in runs.items():
        error = relative(run(), run(kpoints=whole_k))
        print(f"{name}: wedge against whole grid {error:.3e}")
        assert error < 1.0e-6, name


# -- a magnetic group (notes/incompat/magwedge.md) ------------------------------


def _magnetic_text(key: str) -> str:
    """The three magnetic cells of the record, as committed inputs edited in place."""
    if key == "ni-z":
        return (CASES / "ni-soc-nosym.in").read_text().replace(" nosym = .true.,", "")
    if key == "alas-b":
        return (CASES / "alas-magnetoelectric.in").read_text().replace(
            "nosym = .true., noinv = .true.,", "").replace(" 2 2 2 0 0 0", " 4 4 4 0 0 0")
    if key == "se-b":
        return (CASES / "se-trigonal-soc.in").read_text().replace(
            "nosym = .true., noinv = .true.,",
            "starting_magnetization(1) = 0.01, angle1(1) = 0.0, B_field(3) = 0.02,",
        ).replace(" 2 2 2 0 0 0", " 3 3 3 0 0 0")
    if key == "h3-b":
        return (CASES / "h3-chain-lsda-fixed.in").read_text().replace(
            "nosym = .true.", "").replace("noinv = .true.", "").replace(
            " 1 1 8 0 0 0", " 2 2 8 0 0 0").replace(
            "occupations = 'fixed'",
            "occupations = 'smearing', smearing = 'gaussian', degauss = 0.01").replace(
            "tot_magnetization = 1", "B_field(3) = 0.03")
    raise KeyError(key)


@lru_cache(maxsize=2)
def magnetic(key: str):
    """The SCF of a magnetic cell with its symmetry on, at ``conv_thr = 1e-10``."""
    from defuqumat.io.pwin import parse_pw_input

    system = build_system(parse_pw_input(_magnetic_text(key)))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return system, pseudos, run_scf(system, pseudos, conv_thr=1.0e-10, max_iterations=200)


def _antisymmetric(t):
    t = np.asarray(t)
    return 0.5 * (t - np.swapaxes(t, -1, -2))


def test_a_magnets_conductivity_on_a_wedge_is_the_whole_grid_with_its_hall_part_s():
    """``sigma_ab`` of fcc nickel with the moment along z, on its magnetic wedge.

    16 operations, 8 of them with time reversal, 13 of 64 points. Measured on
    the workstation (2026-11-26): ``sigma`` 6.0e-9 of ``max|sigma|``, its
    antisymmetric part 4.0e-8 of its own scale, ``sigma_xy(0)`` -742.2247
    against -742.2246 S/cm. Taking the anti-unitary operations as unitary
    removes the whole Hall part (``notes/incompat/magwedge.md``).
    """
    from defuqumat.workflows.conductivity import run_conductivity

    system, pseudos, scf = magnetic("ni-z")
    group = system.symmetry_group()
    assert system.kpoints.nk == 13 and int(np.sum(group.t_rev_array())) == 8
    options = dict(nbnd=36, window=0.6, nw=61, broadening=0.02,
                   fermi_energy=float(scf.fermi_energy))
    wedge = run_conductivity(system, pseudos, scf.density, **options)
    whole = run_conductivity(system, pseudos, scf.density,
                             kpoints=full_mesh(system, 4), **options)
    hall = _antisymmetric(whole.sigma)
    assert np.max(np.abs(hall)) > 1.0e-2 * np.max(np.abs(whole.sigma))
    assert relative(wedge.sigma, whole.sigma) < 1.0e-6
    assert relative(_antisymmetric(wedge.sigma), hall) < 1.0e-5
    assert abs(float(np.real(whole.hall_conductivity[0, 1]))) > 100.0


def test_a_magnetic_insulators_tensors_on_a_wedge_are_the_whole_grid_s():
    """AlAs with spin-orbit coupling in ``B_field(3) = 0.05``, ``-4 2'm'``.

    8 operations, 4 with time reversal, 16 of 64 points; every arm passes the
    field the SCF ended with. Measured: the conductivity 2.2e-9 (its Hall part
    9.3e-7 of its own scale), the localization tensor 4.5e-10, SHG 3.5e-8 (the
    components ``Td`` forbids, which the field creates, 4.8e-7 of their own
    scale; the old real part per k-point missed them by 1.0).
    """
    from defuqumat.workflows.conductivity import run_conductivity
    from defuqumat.workflows.geometry import run_quantum_metric
    from defuqumat.workflows.shg import run_shg

    system, pseudos, scf = magnetic("alas-b")
    assert system.kpoints.nk == 16
    field = dict(field=scf.magnetic_field, field_scale=scf.field_scale)
    whole_k = full_mesh(system, 4)
    sigma = [run_conductivity(system, pseudos, scf.density, nbnd=16, window=0.8,
                              nw=61, broadening=0.02, **field, **k).sigma
             for k in ({}, {"kpoints": whole_k})]
    assert relative(*sigma) < 1.0e-6
    assert relative(_antisymmetric(sigma[0]), _antisymmetric(sigma[1])) < 1.0e-4
    metric = [run_quantum_metric(system, pseudos, scf.density, nbnd=16, **field,
                                 **k).localization_tensor
              for k in ({}, {"kpoints": whole_k})]
    assert relative(*metric) < 1.0e-8
    chi = [np.asarray(run_shg(system, pseudos, scf.density, nbnd=16, window=0.6,
                              nw=61, broadening=0.02, **field, **k).chi)
           for k in ({}, {"kpoints": whole_k})]
    assert relative(*chi) < 1.0e-6
    forbidden = np.ones((3, 3, 3), bool)
    for a, b, c in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        forbidden[a, b, c] = False
    assert np.max(np.abs(chi[1][:, forbidden])) > 1.0e-2 * np.max(np.abs(chi[1]))
    assert relative(chi[0][:, forbidden], chi[1][:, forbidden]) < 1.0e-5


def test_a_magnetic_insulators_shift_current_on_a_wedge_is_the_whole_grid_s():
    """Trigonal selenium in ``B_field(3) = 0.02``, ``32'``, norm-conserving.

    6 operations, 3 with time reversal, 12 of 27 points. Measured: the shift
    current 6.5e-8 and SHG 7.4e-8 against the whole grid; the anti-unitary
    image taken as odd misses the shift current by 1.0.
    """
    from defuqumat.workflows.photocurrent import run_shift_current
    from defuqumat.workflows.shg import run_shg

    system, pseudos, scf = magnetic("se-b")
    assert system.kpoints.nk == 12
    field = dict(field=scf.magnetic_field, field_scale=scf.field_scale)
    whole_k = full_mesh(system, 3)
    shift = [np.asarray(run_shift_current(system, pseudos, scf.density, nbnd=30,
                                          window=0.9, nw=61, broadening=0.02,
                                          **field, **k).sigma)
             for k in ({}, {"kpoints": whole_k})]
    assert relative(*shift) < 1.0e-6
    chi = [np.asarray(run_shg(system, pseudos, scf.density, nbnd=30, window=0.6,
                              nw=61, broadening=0.02, **field, **k).chi)
           for k in ({}, {"kpoints": whole_k})]
    assert relative(*chi) < 1.0e-6


def test_a_magnets_tunnelling_spectrum_on_a_wedge_is_the_whole_grid_s():
    """``run_sts`` on the nickel wedge, the charge and the three spin channels.

    Measured: the charge 2.5e-9, ``m_z`` 5.6e-9, ``m_x`` and ``m_y`` 9.8e-7 and
    8.8e-7 of their own scale (about 1e-2 of ``m_z``); the tip images of the
    unitary half alone left the charge 6.5e-2 off.
    """
    from defuqumat.workflows.stm import run_sts

    system, pseudos, scf = magnetic("ni-z")
    energies = float(scf.fermi_energy) + np.linspace(-0.04, 0.04, 3)
    geometry = dict(height=0.35, axis=2, shape=(6, 6), energies=energies, nbnd=24,
                    conv_thr=1.0e-12)
    whole = run_sts(system, pseudos, scf, grid=(4, 4, 4), **geometry)
    wedge = run_sts(system, pseudos, scf, kpoints=system.kpoints, **geometry)
    right = np.asarray(whole.values_by_spin)
    got = np.asarray(wedge.values_by_spin)
    assert relative(got[0], right[0]) < 1.0e-6
    assert relative(got[3], right[3]) < 1.0e-6
    assert relative(got[1:3], right[1:3]) < 1.0e-4


def test_a_collinear_magnets_tunnelling_spectrum_on_a_wedge_is_the_whole_grid_s():
    """``run_sts`` on a collinear wedge: the three-hydrogen chain in a field.

    ``nspin = 2``, smeared, ``B_field(3) = 0.03`` (0.25 mu_B), ``C4v`` with time
    reversal, 15 of 32 points; a plane normal to x in the vacuum beside the
    chain. Measured: the up and down channels 3.5e-9 and 2.8e-9 of their own
    largest values, where the tip alone is 0.97 and 0.63 off.
    """
    from defuqumat.workflows.stm import run_sts

    system, pseudos, scf = magnetic("h3-b")
    assert system.nspin == 2 and system.kpoints.nk == 15
    assert abs(float(scf.magnetization)) > 0.1
    energies = float(scf.fermi_energy) + np.linspace(-0.04, 0.04, 3)
    geometry = dict(height=0.5, axis=0, shape=(6, 6), energies=energies, nbnd=12,
                    conv_thr=1.0e-12)
    whole = run_sts(system, pseudos, scf, grid=(2, 2, 8), **geometry)
    wedge = run_sts(system, pseudos, scf, kpoints=system.kpoints, **geometry)
    right = np.asarray(whole.values_by_spin)
    got = np.asarray(wedge.values_by_spin)
    for channel in range(2):
        assert relative(got[channel], right[channel]) < 1.0e-6


# -- a spinor without a moment (notes/incompat/magwedge.md, "Verification") -----

#: bcc Nb with spin-orbit coupling and no moment: a norm-conserving, fully
#: relativistic dataset, smeared, on the unshifted 4x4x4 grid (8 of 64 points,
#: the 48 operations of ``Oh`` twice over, the second copy time reversal).
NIOBIUM = """&control
   calculation = 'scf'
/
&system
   ibrav = 3, celldm(1) = 6.24, nat = 1, ntyp = 1, ecutwfc = 30.0,
   noncolin = .true., lspinorb = .true.,
   occupations = 'smearing', smearing = 'mv', degauss = 0.02
/
&electrons
   conv_thr = 1.0e-10, mixing_beta = 0.4
/
ATOMIC_SPECIES
Nb 92.906 Nb.rel-pbe-nc-sg15.UPF
ATOMIC_POSITIONS crystal
Nb 0.0 0.0 0.0
K_POINTS automatic
4 4 4 0 0 0
"""


def test_a_spinor_tunnelling_spectrum_without_a_moment_on_a_wedge_is_the_whole_grid_s(
        monkeypatch):
    """``run_sts`` on bcc Nb's wedge: a norm-conserving spinor with no moment.

    A 6x6 plane at crystal height 0.35 along the third lattice vector, three
    energies at ``E_F - 0.04``, ``E_F``, ``E_F + 0.04`` Ry, ``nbnd = 22``, both
    arms re-solved at ``conv_thr = 1e-12``. Measured by the verifier
    (``notes/incompat/magwedge-ver/sts_spinor.py``, ``sts-nb.log``): the charge
    1.1e-9 of its largest value, 0.24, where the tip alone, with no average
    over its images, is 0.93 off. The control is checked here too, on the raw
    wedge channels the spectrum was completed from.
    """
    from defuqumat.io.pwin import parse_pw_input
    import defuqumat.workflows.stm as stm

    system = build_system(parse_pw_input(NIOBIUM))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    assert system.noncolin and system.nspin_mag == 1 and system.kpoints.nk == 8
    scf = run_scf(system, pseudos, conv_thr=1.0e-10, max_iterations=200)

    captured = []
    original = stm.sample_spectrum

    def recording(*args, **kwargs):
        out = original(*args, **kwargs)
        captured.append(np.array(out[0]))
        return out

    monkeypatch.setattr(stm, "sample_spectrum", recording)
    energies = float(scf.fermi_energy) + np.linspace(-0.04, 0.04, 3)
    geometry = dict(height=0.35, axis=2, shape=(6, 6), energies=energies, nbnd=22,
                    conv_thr=1.0e-12)
    whole = stm.run_sts(system, pseudos, scf, grid=(4, 4, 4), **geometry)
    captured.clear()
    wedge = stm.run_sts(system, pseudos, scf, kpoints=system.kpoints, **geometry)
    right = np.asarray(whole.values).reshape(3, -1)
    assert relative(np.asarray(wedge.values).reshape(3, -1), right) < 1.0e-6

    group = stm._refuse_a_reduced_k_set(system, pseudos)
    nop = len(stm._spatial_operations(group))
    assert group.order == 96 and nop == 48
    raw = captured[0].reshape(captured[0].shape[:2] + (nop, -1))
    assert relative(raw[0, :, 0], right) > 0.1
