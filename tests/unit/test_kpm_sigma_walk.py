"""The KPM conductivity walked over k-chunks against the whole route (P227, memory plan Phase 4).

The velocity tables of :func:`~defuqumat.kpm.conductivity.velocity_tangents` (the
moving projectors and one ``jvp`` tangent per direction, ``(1 + ndir) nk npwx nkb``
complex numbers on the whole grid) are built a chunk of the run's k dial at a time
(:func:`~defuqumat.kpm.conductivity.walked_moments`). The conductivity is a sum over
the whole grid of per-k traces, so the walk is the same sum in another order: the
identity is to round-off, on the default stochastic trace with the control
variate on, where a wrong random key per k-point or a ratio of two sums taken per
chunk would show at the size of the noise. Chunk 3 on the eight points leaves a
padded tail. Silicon at 12 Ry on a 2x2x2 mesh, as in ``test_kpm_conductivity.py``.
"""

from __future__ import annotations

import copy
import functools
import os

import numpy as np
import pytest

import defuqumat  # noqa: F401
from defuqumat import Calculator
from defuqumat.kpm import conductivity
from defuqumat.kpm.conductivity import run_kpm_conductivity

pytestmark = pytest.mark.unit

SILICON = dict(
    lattice="fcc", a=5.398, pseudos={"Si": "Si.pz-vbc.UPF"},
    atoms=[("Si", (0.0, 0.0, 0.0)), ("Si", (0.25, 0.25, 0.25))],
    ecut=163.3, kmesh=(2, 2, 2),
)
#: Measured 2.1e-16 (moments) and 6.9e-15 (sigma), relative to the largest entry,
#: at chunks 1, 2 and 3 on 2026-12-01. The random key folded from the chunk's
#: local index instead of the global one misses by 3.8e-2 (moments) and 8.3e-2
#: (sigma) at chunk 1, and in the variate alone by 7.4e-4 and 5.3e-2.
BOUND = 1e-12


@pytest.fixture(autouse=True)
def _drop_compiled_code():
    yield
    import jax

    jax.clear_caches()


@functools.lru_cache(maxsize=2)
def _silicon(noncolin: bool = False):
    from pathlib import Path

    keywords = dict(SILICON)
    if noncolin:
        keywords["qe"] = {"system": {"noncolin": True}}
    calc = Calculator.from_keywords(pseudo_dir=Path(__file__).parents[1] / "data" / "pseudo",
                                    announce=False, conv_thr=1e-10, **keywords)
    return calc, calc.get_scf()


def _at_batch(calculation, batch):
    moved = copy.copy(calculation)
    moved.k_batch = batch
    return moved


def _options(result):
    return dict(directions=("x", "y"), n_moments=12, n_random=2, window=0.4, delta_e=0.01,
                reference_energy=result.homo)


@functools.lru_cache(maxsize=2)
def _whole(noncolin: bool = False):
    calc, result = _silicon(noncolin)
    return run_kpm_conductivity(calc.system, calc.pseudos, result.density, walk_k=False,
                                calculation=_at_batch(calc.calculation, 1), **_options(result))


def _relative(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(np.asarray(b)).max())


@pytest.mark.parametrize("batch", [1, 2, 3, None])
def test_the_walk_is_the_whole_route(batch):
    """Chunks of 1, 2, 3 (a padded tail) and the whole axis, against ``walk_k=False``.

    The level is put mid-gap from the Ritz values (``reference_energy`` path), so
    the Ritz list's order over chunks is checked too.
    """
    calc, result = _silicon()
    reference = _whole()
    got = run_kpm_conductivity(calc.system, calc.pseudos, result.density,
                               calculation=_at_batch(calc.calculation, batch),
                               **_options(result))
    assert _relative(got.moments, reference.moments) < BOUND
    assert _relative(got.dos_moments, reference.dos_moments) < BOUND
    assert _relative(got.sigma, reference.sigma) < BOUND
    assert abs(got.fermi_energy - reference.fermi_energy) < 1e-12


def test_a_spinor_walks_to_the_whole_route():
    """Silicon as a spinor, chunk 3: the doubled state and the spinor tables walk the same way."""
    calc, result = _silicon(True)
    reference = _whole(True)
    got = run_kpm_conductivity(calc.system, calc.pseudos, result.density,
                               calculation=_at_batch(calc.calculation, 3), **_options(result))
    assert _relative(got.moments, reference.moments) < BOUND
    assert _relative(got.sigma, reference.sigma) < BOUND


def _counted(monkeypatch):
    """Record how many k-points each table build and each orbital build is asked for at once."""
    from defuqumat.projwfc import projections
    from defuqumat.scf.driver import Calculation

    seen = {"tables": [], "orbitals": []}
    at_kcart, orbitals = Calculation.at_kcart, projections.atomic_orbitals

    def counted_at_kcart(self, kcart):
        seen["tables"].append(int(np.shape(kcart)[0]))
        return at_kcart(self, kcart)

    def counted_orbitals(calc, *args, **kwargs):
        seen["orbitals"].append(int(calc.system.kpoints.nk))
        return orbitals(calc, *args, **kwargs)

    monkeypatch.setattr(Calculation, "at_kcart", counted_at_kcart)
    monkeypatch.setattr(projections, "atomic_orbitals", counted_orbitals)
    return seen


def test_the_walk_holds_one_k_point_of_tables_at_a_time(monkeypatch):
    """At the CPU's dial of one k-point, every table and orbital build is asked for one k-point.

    Called with the default arguments only, so the commit before the walk fails
    here on the count (it builds the eight points at once), not on a keyword.
    The compiled table build (``chunk_tables``) calls ``at_kcart`` only while it
    is traced, once per owner, with the chunk's static shape, so the count is
    that shape.
    """
    calc, result = _silicon()
    seen = _counted(monkeypatch)
    options = _options(result)
    run_kpm_conductivity(calc.system, calc.pseudos, result.density,
                         calculation=_at_batch(calc.calculation, 1), **options)
    assert seen["tables"] and max(seen["tables"]) == 1, seen
    assert seen["orbitals"] and max(seen["orbitals"]) == 1, seen
    assert len(seen["orbitals"]) == 8, seen  # every point of the whole grid, once


def test_the_guard_sees_the_whole_grid_on_the_whole_route(monkeypatch):
    """The same count on ``walk_k=False`` reads the eight points: the guard can fire."""
    calc, result = _silicon()
    seen = _counted(monkeypatch)
    run_kpm_conductivity(calc.system, calc.pseudos, result.density, walk_k=False,
                         calculation=_at_batch(calc.calculation, 1), **_options(result))
    assert max(seen["tables"]) == 8, seen
    assert seen["orbitals"] == [8], seen


def test_a_second_walk_compiles_no_step():
    """Every chunk has one shape (the tail is padded), so the step and the table build compile once."""
    calc, result = _silicon()
    calculation = _at_batch(calc.calculation, 3)
    run_kpm_conductivity(calc.system, calc.pseudos, result.density, calculation=calculation,
                         **_options(result))
    before = conductivity.conductivity_sums._cache_size()
    assert before == 1
    (build,) = calculation._kpm_chunk_tables[1].values()  # the compiled table build
    assert build._cache_size() == 1
    run_kpm_conductivity(calc.system, calc.pseudos, result.density, calculation=calculation,
                         **{**_options(result), "seed": 3})
    assert conductivity.conductivity_sums._cache_size() == before
    assert build._cache_size() == 1


def test_the_size_line_does_not_grow_with_the_mesh():
    """The walked estimate is one chunk's, the whole route's grows as ``(1 + ndir) nk npwx nkb``."""
    from defuqumat.kpm.traces import whole_grid_calculation
    from defuqumat.memory import kpm_conductivity_estimate

    calc, _ = _silicon()
    whole = whole_grid_calculation(calc.calculation)
    nk = whole.system.kpoints.nk
    npwx, nkb = whole.basis.planewaves.npwx, whole.projectors.nkb
    key = "velocity tables: moving projectors and one tangent per direction (1+ndir, c_b, npwx, nkb)"
    one = kpm_conductivity_estimate(whole, ndir=3, n_moments=12, chunk=1, variate=True)[1]
    every = kpm_conductivity_estimate(whole, ndir=3, n_moments=12, chunk=None, variate=True)[1]
    assert one[key] == 4 * npwx * nkb * 16
    assert every[key] == nk * one[key]


def test_the_memory_check_runs_before_the_recursion(monkeypatch):
    """With a limit below what the process holds and ``'refuse'``, the step stops before it starts."""
    from defuqumat.memory import MemoryBudgetExceeded

    calc, result = _silicon()
    monkeypatch.setitem(os.environ, "DEFUQUMAT_MEMORY_LIMIT", "1M")
    called = []
    monkeypatch.setattr(conductivity, "walked_moments",
                        lambda *a, **k: called.append(1) or (_ for _ in ()).throw(AssertionError))
    with pytest.raises(MemoryBudgetExceeded, match="KPM conductivity"):
        run_kpm_conductivity(calc.system, calc.pseudos, result.density,
                             calculation=_at_batch(calc.calculation, 1), memory_check="refuse",
                             **_options(result))
    assert not called
