"""The residual (Newton-Krylov) solver with a Hubbard U in a spinor run.

A spinor ``ns`` is complex, ``(4, nslot, ldmx, ldmx)``. The mixing loop carries
it as real and imaginary pairs (``driver._pack_ns``), and until this file the
residual's state kept its real part only, so its ``F`` was not the loop's map:
``accuracy_of(F(x*) - x*)`` read 2.3e-4 at the loop's converged state of the
nickel spiral with a U, against the loop's own 8.9e-10 (``notes/incompat/I72.md``).
:attr:`ScfResidual.ns_complex` carries the pairs, in the loop's order, and
``notes/incompat/residual-spinor-u.md`` has the numbers on the cells measured.

The fast tests pin the packing (a complex ``ns`` in, the same ``ns`` out, and the
loop's own vector), that ``make_residual`` switches the pairs on for a spinor
``ns`` and only for one, and that each regime no cell measured still refuses by
name. The fixed point and Newton against the mixing loop are the slow tests
below, written and not run here (the session's rule).
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf import Calculation, run_scf
from defuqumat.scf.driver import _ns_dtypes, _pack_ns
from defuqumat.scf.potential import scf_accuracy
from defuqumat.scf.residual import ScfResidual, make_residual
from defuqumat.system import build_system
from tests.conftest import GENERATED
from tests.tolerances import TOTAL_ENERGY_RY

PSEUDO = Path(__file__).resolve().parents[1] / "data" / "pseudo"

#: The nickel-iodine spiral of I72, with U = 4 eV on Ni-3d.
NICKEL_SPIRAL_U = (GENERATED / "nii-chain-spiral.in").read_text() + (
    "HUBBARD {atomic}\nU Ni-3d 4.0\n")

#: The iron pair of I73 with U = 4 eV on Fe-3d, both moments along
#: (1, 1, 0)/sqrt(2): with the moment along x alone ``ns`` is real, and a check
#: of the imaginary part would be a null.
IRON_PAIR_U = (GENERATED / "fe2-canted-nosoc.in").read_text().replace(
    "angle2(1) = 0.0", "angle2(1) = 45.0") + "HUBBARD {atomic}\nU Fe-3d 4.0\n"

#: The same nickel chain without the spiral, the moment along (1, 1, 0): its
#: mixing loop did not converge (2.1e-4 after 200 iterations), so the
#: norm-conserving run without a spiral stays refused.
NICKEL_CHAIN_U = (GENERATED / "nii-chain-spiral.in").read_text().replace(
    "    spiral_q(1) = 0.0, spiral_q(2) = 0.0, spiral_q(3) = 0.25\n", "").replace(
    "angle1(1) = 90.0,", "angle1(1) = 90.0, angle2(1) = 45.0,") + (
    "HUBBARD {atomic}\nU Ni-3d 4.0\n")

CONV_THR = 1e-9


def _calculation(text: str) -> Calculation:
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos)


def _spinor_ns(shape, seed=0):
    """A complex ``ns`` with the spinor structure: Hermitian diagonal blocks and
    off-diagonal blocks each other's conjugate transpose."""
    rng = np.random.default_rng(seed)
    _, nslot, m, _ = shape
    ns = np.zeros(shape, dtype=np.complex128)
    for slot in range(nslot):
        for s in (0, 3):
            a = rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))
            ns[s, slot] = 0.5 * (a + a.conj().T)
        b = rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))
        ns[1, slot] = b
        ns[2, slot] = b.conj().T
    return ns


@pytest.mark.unit
def test_a_complex_ns_round_trips_through_the_packing():
    """A complex ``ns`` in, the same ``ns`` out, through ``pack``, ``unpack`` and
    ``flatten``, and the packed block is the mixing loop's own vector.

    ``tau`` follows ``ns`` in the state, so its offset is checked as well. The
    control is the old packing (``ns_complex = False``), which gives back the
    real part only: that is the defect this file is about.
    """
    rho_shape, ns_shape, tau_shape = (4, 2, 3, 2), (4, 2, 5, 5), (4, 2, 3, 2)
    n_rho, n_ns = int(np.prod(rho_shape)), int(np.prod(ns_shape))
    residual = ScfResidual(None, 4, 1e-10, (rho_shape,), n_rho + 2 * n_ns + n_rho,
                           ns_shape=ns_shape, tau_shape=tau_shape, ns_complex=True)
    assert residual.ns_size == 2 * n_ns
    rng = np.random.default_rng(1)
    rho = rng.normal(size=rho_shape)
    tau = rng.normal(size=tau_shape)
    ns = _spinor_ns(ns_shape)
    assert np.max(np.abs(ns.imag)) > 0.1

    x = residual.pack(rho, (), ns, tau)
    assert x.shape == (residual.size,)
    dtype, real = _ns_dtypes(ns)
    assert np.array_equal(x[n_rho:n_rho + 2 * n_ns], _pack_ns(ns, dtype, real))
    rho_back, becsum_back, ns_back, tau_back = residual.unpack(x)
    assert becsum_back == ()
    assert np.array_equal(np.asarray(rho_back), rho)
    assert np.iscomplexobj(np.asarray(ns_back))
    assert np.array_equal(np.asarray(ns_back), ns)
    assert np.array_equal(np.asarray(tau_back), tau)
    assert np.array_equal(np.asarray(residual.flatten(rho, (), ns, tau)), x)

    # A real ``ns`` handed to a spinor state is promoted, not read as pairs.
    real_ns = ns.real.copy()
    assert np.array_equal(np.asarray(residual.unpack(residual.pack(rho, (), real_ns, tau))[2]),
                          real_ns.astype(np.complex128))

    # The control: the real-part packing loses the imaginary part.
    old = ScfResidual(None, 4, 1e-10, (rho_shape,), n_rho + n_ns + n_rho,
                      ns_shape=ns_shape, tau_shape=tau_shape)
    with pytest.warns(np.exceptions.ComplexWarning):
        lost = np.asarray(old.unpack(old.pack(rho, (), ns, tau))[2])
    assert np.array_equal(lost, ns.real)
    assert np.max(np.abs(lost - ns)) == pytest.approx(np.max(np.abs(ns.imag)))


@pytest.mark.unit
def test_a_spinor_hubbard_run_packs_its_ns_as_pairs():
    """``make_residual`` switches the pairs on from the dtype of ``starting_ns``.

    On the nickel spiral the state is the four-channel density and the complex
    ``(4, 1, 5, 5)`` ``ns`` as 200 real numbers, and the starting state round
    trips.
    """
    calculation = _calculation(NICKEL_SPIRAL_U)
    assert calculation.spiral and calculation.is_hubbard
    residual = make_residual(calculation, 34, 1e-10)
    ns = np.asarray(calculation.starting_ns())
    assert np.iscomplexobj(ns) and residual.ns_complex
    assert residual.ns_shape == ns.shape
    grid = tuple(calculation.basis.dense.grid)
    assert residual.size == 4 * int(np.prod(grid)) + 2 * ns.size
    rho = np.asarray(calculation.starting_density())
    x = residual.pack(rho, calculation.starting_becsum(), ns)
    assert np.array_equal(np.asarray(residual.unpack(x)[2]), ns)


@pytest.mark.unit
def test_a_collinear_hubbard_run_keeps_a_real_ns(pseudo_dir):
    """The collinear ``ns`` is real, and its packing is the one it always had."""
    text = (GENERATED / "fe-fsm.in").read_text().replace(
        "    constrained_magnetization = 'fsm'\n", "") + "HUBBARD {atomic}\nU Fe-3d 4.0\n"
    calculation = _calculation(text)
    residual = make_residual(calculation, 16, 1e-10)
    assert residual.ns_shape is not None and not residual.ns_complex
    assert residual.ns_size == int(np.prod(residual.ns_shape))


@pytest.mark.unit
@pytest.mark.parametrize("case, match", [
    ("paw", "PAW dataset"),
    ("spin-orbit", "spin-orbit coupling switched on"),
    ("norm-conserving", "norm-conserving dataset without a spin spiral"),
])
def test_an_unmeasured_spinor_hubbard_regime_is_refused(case, match):
    """Each regime no measured cell carries refuses by name, before any array.

    ``paw`` is the oxygen spiral on its PAW dataset, ``spin-orbit`` the BN layer
    of ``bn-ldau-noncol.in``, a fully-relativistic dataset with the coupling
    on, ``norm-conserving`` the nickel chain without its spiral. The pair with
    a field or a constraint is ``test_residual_fields.py``'s, and the
    ultrasoft spiral ``test_residual_spiral.py``'s.
    """
    if case == "paw":
        text = (GENERATED / "o-chain-spiral-paw.in").read_text() + (
            "HUBBARD {atomic}\nU O-2p 4.0\n")
    elif case == "spin-orbit":
        text = (GENERATED / "bn-ldau-noncol.in").read_text()
    else:
        text = NICKEL_CHAIN_U
    calculation = _calculation(text)
    assert calculation.noncolin and calculation.is_hubbard
    if case == "norm-conserving":
        assert not calculation.spiral and not calculation.is_ultrasoft
    with pytest.raises(NotImplementedError, match=match):
        make_residual(calculation, 40, 1e-10)


def _spinor_stand_in():
    from types import SimpleNamespace

    shape = (4, 1, 5, 5)
    return ScfResidual(SimpleNamespace(magnetic_field=None), 4, 1e-10, ((4, 2, 2, 2),),
                       32 + 2 * int(np.prod(shape)), ns_shape=shape, ns_complex=True)


@pytest.mark.unit
def test_the_autodiff_jacobian_is_refused_with_a_spinor_u():
    """Every number here took the central difference; the forward derivative
    through ``lax.complex`` is not measured, so ``jvp='autodiff'`` refuses before
    the first evaluation of ``F``."""
    from defuqumat.scf.solvers import newton_krylov

    with pytest.raises(NotImplementedError, match="autodiff' with a Hubbard U in a spinor"):
        newton_krylov(_spinor_stand_in(), None, None, None, jvp="autodiff")


@pytest.mark.unit
def test_k_point_pools_are_refused_with_a_spinor_u():
    """The pooled evaluation of ``F`` was not measured with a complex ``ns``."""
    from defuqumat.scf.residual import PooledScfResidual

    with pytest.raises(NotImplementedError, match="spinor run under k-point pools"):
        PooledScfResidual.of(_spinor_stand_in(), None, [], None)


@pytest.mark.unit
def test_the_sternheimer_jacobian_still_refuses_a_spinor_u():
    """``jvp='sternheimer'`` refuses any U (its ``dns`` response is not here),
    and the complex packing must not reach past that."""
    with pytest.raises(NotImplementedError, match="Hubbard U"):
        _spinor_stand_in().sternheimer_jacobian(np.zeros(232), None)


# ---- slow: the fixed point and Newton against the mixing loop ---------------

@pytest.fixture
def _clear_compiled():
    yield
    import jax

    jax.clear_caches()


@lru_cache(maxsize=2)
def _mixed(text: str):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    mixed = run_scf(system, pseudos, calculation=Calculation(system, pseudos),
                    conv_thr=CONV_THR, mixing_beta=0.3, max_iterations=200)
    return system, pseudos, mixed


def _fixed_point(residual, calculation, mixed):
    """``accuracy_of(F(x*) - x*)`` at the loop's state: density part plus ``ns``."""
    r, _ = residual.residual(
        residual.pack(mixed.density, mixed.becsum, mixed.ns, None), None)
    r = np.asarray(r)
    size = int(np.prod(residual.shapes[0]))
    density = float(scf_accuracy(r[:size].reshape(residual.shapes[0]),
                                 calculation.basis.dense, calculation.system.cell))
    return density + float(calculation.ns_accuracy(residual.unpack(r)[2]))


@pytest.mark.regression
@pytest.mark.slow
@pytest.mark.parametrize("text", [NICKEL_SPIRAL_U, IRON_PAIR_U],
                         ids=["nickel-spiral", "iron-pair"])
def test_the_residual_is_the_mixing_loop_s_map_with_a_spinor_u(text, _clear_compiled):
    """The residual's ``F`` and the loop's at the same point, and the control.

    The loop's converged state is its last *output*, ``x* = F(x_in)``, so
    ``accuracy_of(F(x*) - x*)`` is the loop's *next* accuracy and not its last:
    2.51e-8 on the nickel spiral, where the loop stopped at 8.9e-10. So the
    identity is one iteration of the loop itself from ``x*`` (every band at
    ``ethr = 1e-13``), whose accuracy is the same quantity computed with the
    loop's own code from the complex ``ns``: 2.5138374e-8 against the
    residual's 2.5138776e-8 on the spiral (4.0e-13 apart), 9.418323e-9 against
    9.418679e-9 on the iron pair (3.6e-13), and 5.8066e-9 against 5.8054e-9 on
    the pair on a second machine (1.1e-12), ``notes/incompat/residual-spinor-u.md``.
    The difference reads as an absolute floor of the eigensolver, not a
    fraction of the value, so the bound is absolute, 1e-10, six orders below
    the control: the old real-part packing read 2.49e-4 and 2.79e-2.
    """
    import dataclasses
    import warnings

    system, pseudos, mixed = _mixed(text)
    assert mixed.converged
    assert np.max(np.abs(np.asarray(mixed.ns).imag)) > 1e-2
    calculation = Calculation(system, pseudos)
    # The loop's own band count: ``system.nbnd`` is None when the input sets none.
    residual = make_residual(calculation, int(np.shape(mixed.eigenvalues)[-1]), 1e-13)
    assert residual.ns_complex
    fixed = _fixed_point(residual, calculation, mixed)
    with warnings.catch_warnings():
        # One iteration only, so the loop warns that it did not converge.
        warnings.simplefilter("ignore")
        one = run_scf(system, pseudos, calculation=Calculation(system, pseudos),
                      conv_thr=1e-30, mixing_beta=0.3, max_iterations=1,
                      diago_thr_init=1e-13, diago_full_acc=True,
                      starting_density=mixed.density, starting_becsum=mixed.becsum,
                      starting_ns=mixed.ns)
    loop = float(one.history[0]["accuracy"])
    assert fixed == pytest.approx(loop, abs=1e-10)
    old = dataclasses.replace(residual, ns_complex=False,
                              size=residual.size - int(np.prod(residual.ns_shape)))
    with pytest.warns(np.exceptions.ComplexWarning):
        assert _fixed_point(old, calculation, mixed) > 1e3 * loop


@pytest.mark.regression
@pytest.mark.slow
@pytest.mark.parametrize("text, start", [(NICKEL_SPIRAL_U, "loop"), (IRON_PAIR_U, "atomic")],
                         ids=["nickel-spiral-from-the-loop", "iron-pair-from-atoms"])
def test_newton_krylov_finds_the_mixer_s_state_with_a_spinor_u(text, start, _clear_compiled):
    """The same state by both solvers, with Newton converged on its own.

    ``run_scf`` hands the Newton state to the mixing loop, so the final states
    agree whatever map Newton solved (I72); what tells a right map from a wrong
    one is that Newton converged and the loop then had one iteration to do.

    The iron pair starts from the atoms, as the loop does (measured: dE 4.7e-10
    Ry, ``ns_ddot(d ns)`` 3.9e-9, d int abs(m) 2.6e-6). The nickel spiral starts
    from the loop's own converged state with no warm-up (measured: 2 outer
    steps, dE 3.0e-8 Ry against the 1e-9 loop and 6.6e-9 against the same loop
    continued to 1e-11, ``ns_ddot(d ns)`` 1.5e-9, d int abs(m) 5.0e-5): from the
    atoms, with six Kerker steps first, Newton finds another self-consistent
    solution of this cell, 7.3 mRy lower, which the loop also accepts in one
    iteration (``notes/incompat/residual-spinor-u.md``), so the comparison from
    the atoms is not a test of the map there.
    """
    system, pseudos, mixed = _mixed(text)
    if start == "loop":
        seed = {"starting_density": mixed.density, "starting_becsum": mixed.becsum,
                "starting_ns": mixed.ns}
        warmup = 0
    else:
        seed, warmup = {}, 6
    newton = run_scf(
        system, pseudos, calculation=Calculation(system, pseudos),
        conv_thr=CONV_THR, mixing_beta=0.3, max_iterations=200,
        scf_solver="newton-krylov",
        scf_solver_options={"forcing": 0.5, "warmup": warmup}, **seed,
    )
    assert newton.converged and newton.solver.converged
    assert newton.iterations == 1
    assert newton.total_energy == pytest.approx(mixed.total_energy, abs=TOTAL_ENERGY_RY)
    calculation = Calculation(system, pseudos)
    assert float(calculation.ns_accuracy(
        np.asarray(newton.ns) - np.asarray(mixed.ns))) < 100.0 * CONV_THR
    assert abs(newton.absolute_magnetization - mixed.absolute_magnetization) < 1e-3
