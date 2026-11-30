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
* a variable-cell relaxation hands it over too, into its final SCF from
  scratch (where ``pw.x``'s ``reset_gvectors`` calls ``init_ns`` again);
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
    calc = _alas(pseudo_dir)
    seed = np.array(calc.calculation.starting_ns())
    seed[:, 0] *= 0.9                    # a seed that is not init_ns
    seen = _watch(monkeypatch, relax_module)
    relax = calc.get_relax(nstep=2, starting_ns=seed)
    assert len(seen) == 2
    np.testing.assert_array_equal(seen[0][0], seed)
    np.testing.assert_array_equal(seen[1][0], seen[0][1])
    first, second = relax.steps
    np.testing.assert_array_equal(first.ns, seen[0][1])
    assert first.ns_distance_from_start is not None
    assert second.orbital_order is None
    # Started next to its answer: a step of 0.01 alat moves ns by little.
    assert max(second.ns_distance_from_start.values()) < 0.02
    assert max(second.ns_distance_from_start.values()) < max(
        first.ns_distance_from_start.values())


def test_get_relax_starts_from_a_cached_seeded_state(pseudo_dir, monkeypatch):
    calc = _alas(pseudo_dir)
    seed = np.array(calc.calculation.starting_ns()) * 0.9
    scf = calc.get_scf(starting_ns=seed)
    seen = _watch(monkeypatch, relax_module)
    calc.get_relax(nstep=1)
    np.testing.assert_array_equal(seen[0][0], np.asarray(scf.ns))


def test_a_variable_cell_relaxation_hands_ns_to_its_final_scf(pseudo_dir, monkeypatch):
    calc = _alas(pseudo_dir, calculation="vc-relax")
    seen = _watch(monkeypatch, vc_module)
    result = calc.get_relax(variable_cell=True, nstep=1, final_scf=True)
    assert len(seen) == 2
    # Step 1 from init_ns (no seed, no cached state), the final SCF from step 1.
    assert seen[0][0] is None
    np.testing.assert_array_equal(seen[1][0], seen[0][1])
    assert result.scf.ns_distance_from_start is not None
