"""Refusals that existed on one entry point and not on its sibling.

Every case here is the same shape, and it is the shape the capability audit of
2026-08-29 found over and over: a combination this package does not implement is
refused *somewhere* -- in the functional, in the stress, in an upstream driver,
in a docstring -- and a second path reaching the same physics had no check at
all and returned a plausible number. None of them raised; each answered.

* the elastic constants refuse ultrasoft and PAW
  (:func:`~defuqumat.response.elastic.require_a_measured_elastic_regime`) -- and
  :func:`~defuqumat.response.elastic.elastic_constants`, which
  :meth:`defuqumat.calculator.Calculator.get_elastic_constants` calls directly,
  never called the guard that then existed;
* a potential-only functional has no energy to differentiate, and
  ``method='analytic'`` did not go through the functional that says so;
* a magnetic field's energy is outside the reported total, so the stress refuses
  it and the *force* did not;
* ``chi^(2)`` is refused by name by a function that nothing called;
* and five input combinations ``pw.x`` stops on that this reader accepted --
  including an LSDA run with no ``starting_magnetization``, which converges to
  the unpolarized solution and reports success.

They are unit tests on purpose: every one is a guard, so none of them needs an
SCF to fire.
"""

import warnings

import pytest

from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system

pytestmark = pytest.mark.unit


_SILICON = """
&control
  calculation = 'scf'
/
&system
  ibrav = 2, celldm(1) = 10.2, nat = 2, ntyp = 1, ecutwfc = 12.0
  {extra}
/
&electrons
/
ATOMIC_SPECIES
 Si 28.086 Si.pz-vbc.UPF
ATOMIC_POSITIONS crystal
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS automatic
 2 2 2 0 0 0
"""


def _system(extra: str, calculation: str = "scf"):
    text = _SILICON.format(extra=extra)
    if calculation != "scf":
        text = text.replace("calculation = 'scf'", f"calculation = {calculation!r}")
    return build_system(parse_pw_input(text))


# --- the input reader: QE's own checks, which were not made ------------------


def test_lsda_without_a_starting_magnetization_is_refused():
    """``input.f90:1506``. Nothing in the SCF breaks the spin symmetry.

    With every ``starting_magnetization`` at zero the two channels start
    identical, stay identical and converge to the unpolarized solution --
    ``Calculation.starting_density`` says so in its own docstring, and no caller
    enforced it. The run reported success and printed a total magnetization of
    zero. :mod:`defuqumat.scf.continuation` has the equivalent guard on the
    *promotion* path and has had it since P23.
    """
    with pytest.raises(ValueError, match="no starting_magnetization"):
        _system("nspin = 2, occupations = 'smearing', degauss = 0.02")


@pytest.mark.parametrize(
    "extra",
    [
        # Presence, not value: QE's test is ``sm_wasnt_set``, so an explicit
        # zero is a request for the unpolarized solution and is honoured. The
        # smearing is not incidental: ``input.f90`` checks fixed-occupation LSDA
        # *first* (line 784, against 1507 for this one), so a default-occupation
        # input never reaches this rule in either code.
        "nspin = 2, starting_magnetization(1) = 0.0, "
        "occupations = 'smearing', degauss = 0.02",
        # ``two_fermi_energies``: the magnetization is fixed by another route.
        "nspin = 2, tot_magnetization = 1.0",
        # ``tfixed_occ``.
        "nspin = 2, occupations = 'from_input', nbnd = 8",
    ],
)
def test_the_ways_qe_lets_an_lsda_run_off_that_check(extra):
    assert _system(extra).nspin == 2


def test_a_non_self_consistent_run_is_not_asked_for_a_magnetization():
    """``lscf`` is part of QE's condition: an NSCF run converges nothing."""
    assert _system("nspin = 2", calculation="nscf").nspin == 2


def test_an_unknown_occupations_keyword_is_refused():
    """``set_occupations.f90``'s ``CASE DEFAULT``.

    ``Calculation.occupations`` dispatches ``fixed``, ``from_input`` and
    ``tetrahedra*`` and then falls through to the smearing branch with no
    ``else``, so a typo selected Gaussian smearing and ran.
    """
    with pytest.raises(ValueError, match="occupations = 'tetrahedron'"):
        _system("occupations = 'tetrahedron'")


def test_smearing_without_a_width_is_refused():
    """``lgauss = ( degauss > 0.0_dp )``.

    ``degauss`` defaults to zero, and ``(ef - e)/degauss`` is then ``0/0`` at
    whichever band the Fermi bisection lands on: the weights come back with a
    NaN in them and it propagates into the density. The *smearing function's*
    name was already validated, so one half of the pair stopped and the other
    did not.
    """
    with pytest.raises(ValueError, match="no degauss"):
        _system("occupations = 'smearing', smearing = 'gaussian'")


def test_fixed_occupations_with_a_width_only_warns():
    """QE's ``errore(..., -1)``: a negative severity prints and continues."""
    with pytest.warns(UserWarning, match="ignored"):
        _system("occupations = 'fixed', degauss = 0.02")


@pytest.mark.parametrize("component", [1, 2])
def test_an_off_axis_b_field_is_refused_for_a_collinear_run(component):
    """``input.f90:1612``.

    ``Calculation._build_magnetic_field`` slices ``uniform[2:3]`` for a
    collinear run, so the x and y components were dropped in silence: the run
    converged, reported the z component's field energy, and said nothing about
    the other two.
    """
    with pytest.raises(ValueError, match="only B_field"):
        _system(
            "nspin = 2, starting_magnetization(1) = 0.1, "
            "occupations = 'smearing', degauss = 0.02, "
            f"b_field({component}) = 0.01"
        )


def test_the_z_component_alone_is_still_accepted():
    assert _system(
        "nspin = 2, starting_magnetization(1) = 0.1, b_field(3) = 0.01, "
        "occupations = 'smearing', degauss = 0.02"
    ).b_field[2] == 0.01


def test_a_direction_constraint_is_refused_for_a_collinear_run():
    """``add_bfield.f90``'s ``i_cons == 2`` check, made at input time here.

    The penalty is ``(m_z/|m| - cos theta)^2`` and ``_polar_cosine`` reads the
    *last* component of the moment -- which for a collinear one is the moment
    itself, so the cosine is +-1 whatever the density does. The constraint was
    a no-op with a vanishing gradient.
    """
    with pytest.raises(ValueError, match="atomic direction"):
        _system(
            "nspin = 2, starting_magnetization(1) = 0.1, "
            "occupations = 'smearing', degauss = 0.02, "
            "constrained_magnetization = 'atomic direction'"
        )


def test_a_total_moment_constraint_needs_a_vector_to_constrain():
    """``input.f90``: ``i_cons = 3`` requires ``nspin = 4``.

    ``fixed_magnetization`` is a vector; a collinear moment has one component,
    which NumPy broadcasts against the ``(3,)`` target instead of failing.
    """
    with pytest.raises(ValueError, match="'total' requires"):
        _system(
            "nspin = 2, starting_magnetization(1) = 0.1, "
            "occupations = 'smearing', degauss = 0.02, "
            "constrained_magnetization = 'total'"
        )


def test_an_atomic_constraint_needs_something_to_build_its_targets_from():
    """``input.f90``: the targets *are* ``starting_magnetization``."""
    with pytest.raises(ValueError, match="needs some starting_magnetization"):
        _system("nspin = 2, constrained_magnetization = 'atomic', "
                "occupations = 'smearing', degauss = 0.02")


# --- the response and force paths -------------------------------------------


def test_chi2_is_refused_on_the_public_path_and_not_only_by_name():
    """The refusal existed and the only call to it was in a test.

    :func:`~defuqumat.response.nonlinear.susceptibility_field_derivative` is in
    ``__all__`` and its docstring said it was "kept and refused rather than
    exposed" -- it was exposed. The tensor it returns is missing the
    ``<u_i|r_k|u_j>`` term, is 42% wrong on its displacement counterpart, and no
    symmetry check sees the difference. ``allow_incomplete=True`` is how the
    measurements that establish that reach it.
    """
    import inspect

    from defuqumat.response.nonlinear import susceptibility_field_derivative

    signature = inspect.signature(susceptibility_field_derivative)
    assert signature.parameters["allow_incomplete"].default is False
    with pytest.raises(NotImplementedError, match="dvpsi_e2"):
        susceptibility_field_derivative(
            None, None, None, None, None, None
        )


def test_the_elastic_constants_call_the_refusal_that_names_them():
    """``C_ijkl`` refuses an augmented dataset on its own account, not the third
    derivative's, and this entry point has to make the check itself.

    :mod:`defuqumat.response.electrostriction` refuses the elastic half early, so
    the hole this test was written for was on the direct path --
    :meth:`defuqumat.calculator.Calculator.get_elastic_constants`, which is the
    one a user takes. P100 measured ``C_ijkl`` of an augmented dataset 22 per
    cent off and refused it outright; since I87 the two missing tangents
    (``ort`` and ``dLambda``) are in, the whole-k route runs, and the guard
    refuses only the walked route and a strain response without them
    (``tests/unit/test_elastic_augmented.py`` fires each).
    """
    import inspect

    from defuqumat.response import elastic

    body = inspect.getsource(elastic.elastic_constants)
    assert "require_a_measured_elastic_regime(calculation," in body


@pytest.mark.parametrize(
    "guard, name",
    [
        ("reject_potential_only", "the meta-GGA refusal"),
        ("reject_magnetic_field", "the magnetic-field refusal"),
        ("reject_tensor_moment_constraint", "the tensor-moment refusal"),
    ],
)
def test_every_force_method_passes_the_same_guards(guard, name):
    """Before dispatch, so the analytic route is covered too.

    The analytic forces are a transcription of QE's six expressions and share no
    machinery with :func:`~defuqumat.forces.energy.energy_at`, so a refusal
    written into the functional never reached ``method='analytic'``: a
    Tran-Blaha run came back with a force. The field refusal is the stress
    path's (:func:`defuqumat.stress.energy.require_a_differentiable_cell`), which
    the force path did not have at all.
    """
    import inspect

    import defuqumat.forces as forces

    assert f"{guard}(calculation)" in inspect.getsource(forces.compute_forces), name


# -- a refusal that named the wrong missing term -------------------------------

def _metallic_calculation():
    """The least that :func:`require_a_sternheimer_regime` reads, on a metal.

    A stub rather than a real :class:`~defuqumat.scf.driver.Calculation`: the
    guard is a guard, it reads seven attributes, and building an SCF to reach it
    would be the slow way to check a message.
    """
    import types

    system = build_system(parse_pw_input(
        _SILICON.format(extra="occupations = 'smearing', degauss = 0.02")
    ))
    return types.SimpleNamespace(
        system=system, gamma_only=False, noncolin=False, is_hubbard=False,
        spiral=None, nspin=1, two_fermi_energies=False, functional=None,
        # ``require_a_symmetrisable_response`` runs first and only asks whether
        # the wedge can be completed; ``nosym`` is how the input above is *not*
        # written, so the group is what it reads.
        symmetries=types.SimpleNamespace(nsym=1),
    )


def test_the_strain_response_refuses_an_augmented_metal():
    """A smeared norm-conserving metal runs (``notes/incompat/I88.md``); an
    ultrasoft or PAW one stays refused, for the phonon's reason one coordinate
    over, and the message must name that rather than the old missing shift."""
    import types

    from defuqumat.response.strain import strain_response

    stub = types.SimpleNamespace(**vars(_metallic_calculation()), is_ultrasoft=True)
    with pytest.raises(NotImplementedError) as raised:
        strain_response(stub, None, [[0.0]], None)
    message = str(raised.value)
    assert "ultrasoft or PAW" in message and "metal" in message
    assert "epsilon_infinity" not in message


def test_the_strain_response_refuses_a_metal_on_a_wedge():
    """The shift is measured on a ``nosym`` cell only; a wedge metal is refused."""
    import types

    from defuqumat.response.strain import strain_response

    stub = types.SimpleNamespace(**vars(_metallic_calculation()), is_ultrasoft=False,
                                 _symmetry_maps=object())
    with pytest.raises(NotImplementedError) as raised:
        strain_response(stub, None, [[0.0]], None)
    assert "symmetry-reduced k-set" in str(raised.value)


def test_the_strain_response_refuses_a_walked_metal(monkeypatch):
    """The k-walked route has no Fermi-level shift, so a metal there is refused.

    ``_streams`` is the function :func:`strain_response` asks; patching it is
    seen only if the refusal below fires with its own message, which is what is
    asserted, so a rename that stopped the call would fail this test.
    """
    import types

    import defuqumat.response.efield as efield
    from defuqumat.response.strain import strain_response

    monkeypatch.setattr(efield, "_streams", lambda *args, **kwargs: True)
    stub = types.SimpleNamespace(**vars(_metallic_calculation()), is_ultrasoft=False)
    with pytest.raises(NotImplementedError) as raised:
        strain_response(stub, None, [[0.0]], None)
    message = str(raised.value)
    assert "walked a k-chunk" in message and "Fermi-level shift" in message


def test_the_elastic_constants_refuse_a_walked_metal(monkeypatch):
    """:meth:`Calculator.get_elastic_constants` reaches :func:`elastic_constants`
    directly, so its own walked-metal refusal is tested apart from the strain
    response's: ``chunked_gradient_tangent`` has no ``wg``/``wk`` split."""
    import types

    import defuqumat.response.efield as efield
    from defuqumat.response.elastic import elastic_constants

    monkeypatch.setattr(efield, "_streams", lambda *args, **kwargs: True)
    stub = types.SimpleNamespace(
        **vars(_metallic_calculation()), is_ultrasoft=False,
        occupations=lambda eigenvalues: (eigenvalues, {}))
    response = types.SimpleNamespace(converged=True, history=[])
    with pytest.raises(NotImplementedError) as raised:
        elastic_constants(stub, None, [[0.0]], None, response)
    message = str(raised.value)
    assert "metal walked a k-chunk" in message and "wg/wk split" in message


def test_the_strain_response_admits_a_smeared_metal_past_its_guards():
    """The shared guard no longer refuses a smearing metal for the strain.

    The stub carries no states, so the call fails *after* every refusal; what
    is asserted is that the failure is not a ``NotImplementedError``.
    """
    import types

    from defuqumat.response.strain import strain_response

    stub = types.SimpleNamespace(**vars(_metallic_calculation()), is_ultrasoft=False)
    with pytest.raises(Exception) as raised:
        strain_response(stub, None, [[0.0]], None)
    assert not isinstance(raised.value, NotImplementedError), str(raised.value)


def test_the_strain_response_still_refuses_tetrahedra():
    """Tetrahedra stay refused inside the shared guard (``dfpt_tetra_beta``)."""
    import types

    from defuqumat.response.strain import strain_response

    system = build_system(parse_pw_input(
        _SILICON.format(extra="occupations = 'tetrahedra_opt'")
    ))
    stub = types.SimpleNamespace(**vars(_metallic_calculation()), is_ultrasoft=False)
    stub.system = system
    with pytest.raises(NotImplementedError) as raised:
        strain_response(stub, None, [[0.0]], None)
    assert "dfpt_tetra_beta" in str(raised.value)


def test_the_electric_field_still_refuses_a_metal_by_definition():
    """The sibling keeps the other message, because for *it* the statement is
    true: the quantity does not exist for a metal at all."""
    from defuqumat.response.efield import dielectric_tensor

    with pytest.raises(NotImplementedError) as raised:
        dielectric_tensor(_metallic_calculation(), None, [[0.0]], None)
    assert "epsilon_infinity" in str(raised.value)


def _calculation_with_a_field(extra: str, pseudo_dir):
    """A real :class:`~defuqumat.scf.Calculation`, because the stub has no field.

    ``magnetic_field`` is built in the constructor
    (:meth:`~defuqumat.scf.driver.Calculation._build_magnetic_field`) and is
    ``None`` unless the input asked for one, so the namespace above cannot say
    whether the guard fires for the right reason. Silicon at ``ecutwfc = 12``
    with a spin axis costs a basis and a projector table and no SCF at all.
    """
    from defuqumat.pseudo import read_upf
    from defuqumat.scf import Calculation

    system = _system(extra)
    pseudos = tuple(
        read_upf(pseudo_dir / s.pseudo_file) for s in system.structure.species
    )
    return Calculation(system, pseudos)


#: ``tot_magnetization`` is there because ``pw.x`` demands it of a fixed
#: occupation with a spin axis, not because the field needs it.
_A_FIELD_BY_HAND = (
    "nspin = 2, starting_magnetization(1) = 0.1, tot_magnetization = 0.0\n"
    "  B_field(3) = 0.01"
)
_A_CONSTRAINED_MOMENT = (
    "nspin = 2, starting_magnetization(1) = 0.1, tot_magnetization = 0.0\n"
    "  constrained_magnetization = 'fsm', lambda = 0.02"
)


@pytest.mark.parametrize(
    "extra", [_A_FIELD_BY_HAND, _A_CONSTRAINED_MOMENT],
    ids=["a field by hand", "a constrained moment"],
)
def test_the_sternheimer_stack_refuses_a_magnetic_field(extra, pseudo_dir):
    """The response was built from the **input** field, not the converged one.

    Ten call sites across the stack take ``calculation.potential(density)``
    with no field argument, so each falls back to ``self.magnetic_field`` --
    what the input asked for. ``reducebf`` scales a field away over the SCF
    (7% of its input value after 25 iterations at 0.9) and the fixed-spin-moment
    scheme replaces it outright, so that is not the field the density belongs
    to. Every eigenvalue entering the solve would be shifted, and the screened
    tensor would still come back symmetric and positive.

    The guard is checked on the *calculation* alone, which is what lets one
    assertion stand for all seven entry points that share it.
    """
    from defuqumat.response.sternheimer import require_a_sternheimer_regime

    calculation = _calculation_with_a_field(extra, pseudo_dir)
    assert calculation.magnetic_field is not None
    with pytest.raises(NotImplementedError) as raised:
        require_a_sternheimer_regime(
            calculation, metals=True, spin_polarized=True,
        )
    message = str(raised.value)
    assert "magnetic field or a constrained moment" in message
    # It must name the pair that would fix it, not just say no.
    assert "field_scale" in message and "SCFResult.magnetic_field" in message


def test_the_field_refusal_fires_before_the_regime_flags(pseudo_dir):
    """It must not be reachable only when a caller opts into ``nspin = 2``.

    The flags ``metals`` and ``spin_polarized`` are per-quantity claims, and
    ``occupations != 'fixed'`` or ``nspin = 2`` would otherwise answer first --
    so a smeared magnetic run would be refused with a message about metals and
    the field would go unmentioned. Five of the seven entry points pass neither
    flag.
    """
    from defuqumat.response.sternheimer import require_a_sternheimer_regime

    calculation = _calculation_with_a_field(
        _A_FIELD_BY_HAND.replace("tot_magnetization = 0.0", "")
        + "\n  occupations = 'smearing', degauss = 0.02",
        pseudo_dir,
    )
    with pytest.raises(NotImplementedError) as raised:
        require_a_sternheimer_regime(calculation)
    assert "magnetic field" in str(raised.value)


# -- gamma-only storage, carried by one route and not by its transcription -----

@pytest.mark.parametrize(
    "entry, term",
    [
        ("forces", "force_us"),
        ("stress", "stres_knl"),
    ],
)
def test_the_transcribed_force_and_stress_refuse_gamma_storage(entry, term):
    """The autodiff route carries the half-sphere rule and the transcription did not.

    ``K_POINTS gamma`` stores one plane wave of each ``(G, -G)`` pair, so a sum
    over the stored list is half the sum it looks like.
    :func:`~defuqumat.forces.energy.energy_at` takes ``gamma_only`` as a static
    argument and threads it through the kinetic term, the norms and the nonlocal
    block; neither transcription contained the string at all, so ``force_us``
    summed ``<beta|psi>`` and ``stres_knl`` summed ``|c_G|^2`` over half a
    sphere and returned a force and a stress that are finite, correctly
    symmetric and wrong by about a factor of two in those terms.

    The guard is tested by *firing* it rather than by reading a clean zero: a
    stub with ``gamma_only`` set is the whole input, since the refusal is the
    first statement of each entry point and reads one attribute.
    """
    import types

    from defuqumat.forces.analytic import analytic_forces
    from defuqumat.stress.analytic import analytic_terms

    entry_point = {"forces": analytic_forces, "stress": analytic_terms}[entry]
    stub = types.SimpleNamespace(gamma_only=True, noncolin=False)
    with pytest.raises(NotImplementedError) as raised:
        entry_point(stub, None)
    message = str(raised.value)
    assert "gamma-only storage" in message
    assert term in message
    # The escape is exact and the message has to name it, since the refusal is
    # otherwise a dead end on a cell that only fits in memory this way.
    assert "K_POINTS automatic, 1 1 1 0 0 0" in message

    # And it does not fire on an ordinary run, which is the half of a guard that
    # a test asserting only the raise cannot tell from a guard that always fires.
    ordinary = types.SimpleNamespace(gamma_only=False, noncolin=True)
    with pytest.raises(NotImplementedError) as raised:
        entry_point(ordinary, None)
    assert "gamma" not in str(raised.value)


@pytest.mark.parametrize("entry", ["angular_momenta", "spin_chi0"])
def test_two_more_consumers_take_gamma_storage_and_keep_their_siblings(entry):
    """Gamma storage is unfolded now, and the regime refusals beside it stand.

    The site-resolved ``<L>``, ``<S>`` and ``<J>`` and the transverse ``chi_0``
    used to refuse a half sphere here; both now put the states on the whole
    sphere before their contraction (``scf/whole_sphere.py``,
    ``tests/regression/test_gamma_consumers.py`` for the numbers). What must
    not have gone with that refusal is the next one in each guard: a spin
    spiral for the angular momenta, a PAW dataset for the magnon.
    """
    import types

    if entry == "angular_momenta":
        from defuqumat.projwfc.angular_momentum import (
            _refuse_what_is_not_written as guard,
        )
        gamma = types.SimpleNamespace(gamma_only=True, spiral=None, pseudos=(),
                                      projectors=types.SimpleNamespace(qq=None))
        # A norm-conserving spiral is projected now (I24), and an ultrasoft or
        # PAW one since P203, so the refused sibling is the augmented spiral on
        # a fully relativistic dataset.
        sibling = types.SimpleNamespace(
            gamma_only=True, spiral=object(), is_ultrasoft=True,
            pseudos=(types.SimpleNamespace(has_so=True),))
        word = "fully relativistic ultrasoft or PAW"
    else:
        from defuqumat.tddft.spinchi0 import require_a_transverse_regime as guard

        gamma = None  # the remaining checks read a whole calculation
        sibling = types.SimpleNamespace(
            gamma_only=True, is_paw=True, is_ultrasoft=False, spiral=None,
            is_hubbard=False, nspin=2, system=types.SimpleNamespace(),
        )
        word = "PAW"

    if gamma is not None:
        guard(gamma)  # silent: nothing about the storage is refused
    with pytest.raises(NotImplementedError) as raised:
        guard(sibling)
    assert word in str(raised.value)
    assert "gamma-only storage" not in str(raised.value)


def test_the_conductivity_forwards_tau_to_both_potential_builds():
    """It took ``tau``, handed it to the bands, and rebuilt the potential without it.

    A potential-only meta-GGA inverts this package's usual rule: ``v_x`` *is*
    the expression rather than the gradient of one, so it is a function of
    ``tau`` and a potential built without it cannot be built at all. ``tau``
    was accepted at the top of ``run_conductivity`` and forwarded to
    ``fixed_density_states``, which passes it at its own
    ``calculation.potential`` call -- and then the second build here dropped
    it, so a ``tb09`` or ``bj06`` run raised about a missing kinetic energy
    density **after** diagonalising three times the occupied bands at every
    k-point. The cost is the point: a refusal at the top would have been fine,
    a crash at the end is not.

    Source inspection rather than a meta-GGA run, and the claim is narrow
    enough for it: what was wrong was a missing keyword at a call site, and
    what is asserted is that the keyword is there at every
    ``calculation.potential`` in a function that accepts ``tau``.
    """
    import inspect

    from defuqumat.workflows import conductivity, nesting, nscf, topology

    def argument_list(text: str) -> str:
        """Everything up to the matching close paren, comments removed.

        Two ways the first drafts of this test could not fail. It stopped at
        the first ``)``, which is ``jnp.asarray(density)`` and not the end of
        the call; and it then matched ``tau=`` inside the *comment* that
        explains the fix, so deleting the keyword left the test passing. Both
        are the trap this file is full of, arriving in the test that checks for
        it.
        """
        depth, out = 1, []
        for character in text:
            depth += (character == "(") - (character == ")")
            if depth == 0:
                break
            out.append(character)
        assert depth == 0, "unbalanced parentheses in the call"
        code = "\n".join(
            line.split("#")[0] for line in "".join(out).splitlines()
        )
        assert "#" not in code
        return code

    # ``topology`` joined with I13: its source now takes ``tau`` and builds
    # the frozen potential itself.
    for module in (conductivity, nscf, topology):
        source = inspect.getsource(module)
        calls = source.split("calculation.potential(")[1:]
        assert calls, f"{module.__name__} no longer builds a potential"
        for call in calls:
            head = argument_list(call)
            assert "tau=" in head, (
                f"{module.__name__} rebuilds the potential without tau"
            )

    # ``nesting`` takes ``tau`` too and is *not* in the loop above on purpose:
    # it forwards it to the band solve and never builds a potential of its own,
    # so there is nothing here for it to drop. Asserting that keeps the set
    # honest if it ever grows one.
    assert "calculation.potential(" not in inspect.getsource(nesting)


def test_the_magnetoelectric_ground_states_take_the_inputs_mixing(monkeypatch):
    """``get_magnetoelectric_tensor`` hands the input's ``mixing_beta`` to its SCFs.

    The six ground states are ``run_scf`` calls inside the workflow, and before
    this they received ``scf_options`` alone, so every one ran at the driver's
    default mixing whatever the input said (``PLAN.md`` P57, Cr2O3).
    """
    import defuqumat.scf.driver as driver
    from defuqumat import Calculator

    seen = {}

    class Stop(Exception):
        pass

    def recording(system, pseudos, **options):
        seen.update(options)
        raise Stop

    monkeypatch.setattr(driver, "run_scf", recording)
    calculator = Calculator.from_file(
        "tests/data/qe/alas-magnetoelectric.in", pseudo_dir="tests/data/pseudo",
        announce=False)
    try:
        calculator.get_magnetoelectric_tensor(directions=(2,))
    except Stop:
        pass
    assert seen.get("mixing_beta") == 0.7


def test_the_strain_response_refuses_a_metal_with_a_full_top_band():
    """``I88`` third fix round: a metal whose highest band holds more than
    ``STRAIN_TOP_BAND_OCCUPATION`` (1e-12) is refused, and one below it is not.

    The limit was measured, not inherited: on the Fermi-Dirac copy of
    ``al2-metal.in`` the elastic constants are 4.0e-4 off with 6.6e-10 in the
    top band, so QE's 6.96e-5, the limit before this round, admitted a wrong
    answer. The stub is a Gaussian metal at ``degauss = 0.02``; the top band
    is put where its occupation is a factor of about 3 above the limit, then
    about 3 below, and at 1e-6, which the old limit let through.
    """
    import numpy as np

    from defuqumat.response.strain import (
        STRAIN_SMEARING_SMALL,
        STRAIN_TOP_BAND_OCCUPATION,
        _require_an_empty_top_band,
    )
    from defuqumat.scf.occupations import smearing_order, wgauss

    assert STRAIN_TOP_BAND_OCCUPATION == STRAIN_SMEARING_SMALL == 1e-12
    calculation = _metallic_calculation()
    degauss = float(calculation.system.degauss)
    order = smearing_order(calculation.system.smearing)
    level = 0.5

    def top_band_at(x):
        bands = np.array([[[0.1, 0.3, level + x * degauss]]])
        held = abs(float(wgauss(-x, order)))
        return bands, held

    for x in (4.80, 3.36):
        hot, held = top_band_at(x)
        assert held > 2.0 * STRAIN_TOP_BAND_OCCUPATION
        with pytest.raises(NotImplementedError) as raised:
            _require_an_empty_top_band(calculation, hot, level)
        assert "Raise nbnd" in str(raised.value)
        assert "band 3" in str(raised.value)
        assert "1e-12" in str(raised.value)
    assert abs(float(wgauss(-3.36, order)) - 1e-6) < 2e-7
    cold, held = top_band_at(5.10)
    assert held < 0.5 * STRAIN_TOP_BAND_OCCUPATION
    _require_an_empty_top_band(calculation, cold, level)


def test_the_strain_route_cuts_the_smearing_tighter_than_the_phonon():
    """The phonon keeps QE's cutoff (it is checked against ``ph.x``); the
    strain response's projector runs to where the smearing is 1e-12, which is
    what took a Methfessel-Paxton and a Gaussian metal from -4.6e-4 and
    +8.7e-5 to the stencil's truncation (``notes/incompat/I88.md``)."""
    import types

    from defuqumat.response.sternheimer import _SMALL, smearing_of
    from defuqumat.response.strain import STRAIN_SMEARING_SMALL

    calculation = _metallic_calculation()
    level = types.SimpleNamespace(fermi_energy=0.5)
    phonon = smearing_of(calculation, level)
    strain = smearing_of(calculation, level, small=STRAIN_SMEARING_SMALL)
    assert phonon.small == _SMALL
    assert strain.small == 1e-12
    assert strain.cutoff > phonon.cutoff > 0.5


# -- a fixed tensor moment, the constrained moment of the occupation matrix ----

def _bn_spinor_dft_u(pseudo_dir):
    """``bn-ldau-noncol.in`` at 20 Ry and one k-point, with P62e's fixed ``L . S`` of N 2p."""
    from defuqumat.pseudo import read_upf
    from defuqumat.scf.driver import Calculation
    from tests.conftest import GENERATED

    text = (GENERATED / "bn-ldau-noncol.in").read_text().replace(
        "ecutwfc = 35", "ecutwfc = 20").replace("ecutrho = 350.0", "ecutrho = 160.0").replace(
        "3 3 1 0 0 0", "1 1 1 0 0 0").replace(
        " &system", " &system\n    tensor_moment_penalty = 20.0") + (
        "TENSOR_MOMENTS\n N-2p 1 1 0 0 -0.40\n")
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(pseudo_dir / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos)


def test_a_fixed_tensor_moment_is_refused_by_the_force_and_the_stress(pseudo_dir):
    """The penalty is outside the reported total, as a constrained moment's field is.

    The SCF converges ``E + E_pen`` and the force and stress differentiate ``E``
    alone, so ``lambda (w - w_target) dw/dx`` through the moving Hubbard
    projectors is missing and the answer is finite and symmetric. On
    ``419b5fb7`` neither guard looked at ``hubbard.constraints``
    (audit 2026-11-20c #21). The force is refused before it reads the state,
    so an empty one serves; the same spinor DFT+U cell without the constraint
    passes both guards.
    """
    import copy
    import dataclasses

    import jax.numpy as jnp

    from defuqumat.forces import compute_forces
    from defuqumat.forces.energy import FrozenState
    from defuqumat.stress.energy import require_a_differentiable_cell

    constrained = _bn_spinor_dft_u(pseudo_dir)
    assert constrained.hubbard.constraints is not None and constrained.noncolin
    with pytest.raises(NotImplementedError, match="TENSOR_MOMENTS") as raised:
        require_a_differentiable_cell(constrained)
    assert "the stress" in str(raised.value)
    empty = FrozenState(jnp.zeros((1, 1, 1, 1)), jnp.zeros((1, 1, 1)), jnp.zeros((1, 1, 1)))
    for method in ("autodiff", "analytic"):
        with pytest.raises(NotImplementedError, match="TENSOR_MOMENTS") as raised:
            compute_forces(constrained, empty, method=method)
        assert "the forces" in str(raised.value)

    from defuqumat.forces.energy import reject_tensor_moment_constraint

    free = copy.copy(constrained)
    free.hubbard = dataclasses.replace(constrained.hubbard, constraints=None)
    assert free.is_hubbard and free.hubbard.constraints is None
    reject_tensor_moment_constraint(free)
    require_a_differentiable_cell(free)


def test_dE_dq_passes_the_tensor_moment_guard():
    """The spiral's gradient has the same missing term, through ``wfcU(q)``.

    Since the audit of 2026-11-20b (#1, #2) ``dE/dq`` carries ``E_U`` and rebuilds
    the Hubbard projectors at the traced ``q``, so a penalty on ``w`` moves with
    ``q`` as it moves with the atoms.
    """
    import inspect

    from defuqumat.forces.spiral import _require_a_differentiable_spiral

    body = inspect.getsource(_require_a_differentiable_spiral)
    assert 'reject_tensor_moment_constraint(calculation, "dE/dq")' in body
