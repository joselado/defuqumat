"""A relaxation under a Hubbard U starts each later step from the last converged ``ns``.

``PLAN.md`` P214 (Stage 8a of ``plans/spin-orbital-model.md``).
``extrapolate_charge`` in ``pw.x`` moves the density and leaves ``rho%ns``
alone, so every ionic step after the first builds its Hubbard potential from
the previous step's converged occupation matrix. Until P214 ``run_relax``
handed over the density and ``becsum`` only: a later step restarted from
``init_ns``, and a caller's ``starting_ns`` reached every step as the raw seed.

What is asserted is the hand-over, on AlAs with a U on the As 4p shell (one
solution, norm-conserving, a few seconds):

* step 1 is started from the caller's ``starting_ns`` and step 2 from step 1's
  converged ``ns``, which at master was ``None`` (``init_ns``) without a seed
  and the seed again with one;
* every step carries ``ns``, ``ns_distance_from_start`` and, given a basis,
  the orbital order; step 2 moved ``ns`` by little, since it started next to
  its answer;
* a variable-cell relaxation hands it over too, from step to step and into
  its final SCF from scratch, as ``pw.x`` does with ``read_ns`` after
  ``reset_gvectors`` (``run_pwscf.f90:294-298``);
* ``Calculator.get_relax`` starts the first step from a cached seeded state.

The FeO measurement, where a later step from ``init_ns`` leaves the ordered
state, is the record in ``notes/spin-orbital/stage8/``.
"""

import numpy as np
import pytest

import defuqumat.workflows.relax as relax_module
import defuqumat.workflows.vc_relax as vc_module
from defuqumat import Calculator

pytestmark = pytest.mark.unit


def _alas(pseudo_dir, shift=0.01, calculation="relax"):
    return Calculator.from_keywords(
        lattice="fcc", a=5.596,
        atoms=[("Al", (0, 0, 0)), ("As", (0.25 + shift, 0.25, 0.25))],
        pseudos={"Al": "Al.pz-vbc.UPF", "As": "As.pz-bhs.UPF"},
        pseudo_dir=str(pseudo_dir), ecut=136.0, kmesh=(2, 2, 2),
        hubbard={"U": {"As-4p": 3.0}},
        qe={"control": {"calculation": calculation}, "system": {"nosym": True},
            "electrons": {"conv_thr": 1e-9, "mixing_beta": 0.7}})


def _watch(monkeypatch, module):
    seen = []
    real = module.run_scf

    def recording(*args, **kwargs):
        start = kwargs.get("starting_ns")
        result = real(*args, **kwargs)
        seen.append((None if start is None else np.array(start), np.array(result.ns)))
        return result

    monkeypatch.setattr(module, "run_scf", recording)
    return seen


def test_each_later_step_starts_from_the_last_converged_ns(pseudo_dir, monkeypatch):
    from defuqumat.hubbard.orbitals import OrbitalBasis

    calc = _alas(pseudo_dir)
    seed = np.array(calc.calculation.starting_ns())
    seed[:, 0] *= 0.9                    # a seed that is not init_ns
    # Under nosym the three 4p orbitals are three copies of one singlet, so the
    # reference that orders them is named.
    basis = OrbitalBasis.from_calculation(calc.calculation,
                                          reference={1: np.diag([1.0, 2.0, 3.0])})
    seen = _watch(monkeypatch, relax_module)
    relax = calc.get_relax(nstep=2, starting_ns=seed, orbital_basis=basis)
    assert len(seen) == 2
    np.testing.assert_array_equal(seen[0][0], seed)
    np.testing.assert_array_equal(seen[1][0], seen[0][1])
    first, second = relax.steps
    np.testing.assert_array_equal(first.ns, seen[0][1])
    assert first.ns_distance_from_start is not None
    # The order read in the one basis on every step: the As 4p triplet holds
    # the three electrons of each channel.
    assert set(second.orbital_order) == {1} and set(first.orbital_order) == {1}
    # Started next to its answer: measured 1.2e-4 (REVIEW.md of Stage 8).
    assert max(second.ns_distance_from_start.values()) < 1e-3
    assert max(second.ns_distance_from_start.values()) < max(
        first.ns_distance_from_start.values())


def test_get_relax_starts_from_a_cached_seeded_state(pseudo_dir, monkeypatch):
    from defuqumat.calculator import _same_start

    calc = _alas(pseudo_dir)
    seed = np.array(calc.calculation.starting_ns()) * 0.9
    scf = calc.get_scf(starting_ns=seed)
    seen = _watch(monkeypatch, relax_module)
    calc.get_relax(nstep=1)
    np.testing.assert_array_equal(seen[0][0], np.asarray(scf.ns))
    # The start is in the key relaxed() compares: another cached state is
    # another relaxation, and the same state is the same one.
    assert _same_start(calc._relax_start({})["starting_ns"], calc._relax_start_ns)
    calc.get_scf(starting_ns=seed * 0.95)
    assert not _same_start(calc._relax_start({})["starting_ns"], calc._relax_start_ns)
    # starting_ns=None is the cold start, and an unconverged cache is no start.
    calc.get_relax(nstep=1, starting_ns=None)
    assert seen[-1][0] is None
    calc.get_scf(max_iterations=1)
    assert not calc.scf_result.converged
    calc.get_relax(nstep=1)
    assert seen[-1][0] is None


def test_a_variable_cell_relaxation_hands_ns_to_its_final_scf(pseudo_dir, monkeypatch):
    calc = _alas(pseudo_dir, calculation="vc-relax")
    seen = _watch(monkeypatch, vc_module)
    result = calc.get_relax(variable_cell=True, nstep=2, final_scf=True)
    assert len(seen) == 3
    # Step 1 from init_ns (no seed, no cached state), step 2 from step 1, the
    # final SCF from step 2.
    assert seen[0][0] is None
    np.testing.assert_array_equal(seen[1][0], seen[0][1])
    np.testing.assert_array_equal(seen[2][0], seen[1][1])
    assert result.scf.ns_distance_from_start is not None


def test_a_resumed_relaxation_starts_from_the_checkpoint_ns(pseudo_dir, monkeypatch, tmp_path):
    """The resumed step takes the ``ns`` of the last converged step, never the caller's seed again."""
    calc = _alas(pseudo_dir)
    seed = np.array(calc.calculation.starting_ns()) * 0.9
    seen = _watch(monkeypatch, relax_module)
    relax_module.run_relax(calc.system, calc.pseudos, nstep=1, starting_ns=seed,
                           checkpoint_dir=tmp_path, conv_thr=1e-9)
    relax_module.run_relax(calc.system, calc.pseudos, nstep=2, starting_ns=seed,
                           checkpoint_dir=tmp_path, conv_thr=1e-9)
    assert len(seen) == 2
    np.testing.assert_array_equal(seen[0][0], seed)
    np.testing.assert_allclose(seen[1][0], seen[0][1], atol=1e-14)
    assert np.abs(seen[1][0] - seed).max() > 1e-3
