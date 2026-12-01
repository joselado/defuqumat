"""A radial transform on a concrete ``|q|`` is evaluated once per distinct value (P220).

:func:`defuqumat.pseudo.formfactors.on_distinct` finds the distinct values of a
concrete ``q`` on the host, transforms them and gathers back; a traced ``q``
takes the whole array. Checked here:

* the gather puts every value back at its own ``q``, on a transform whose
  value at each ``q`` is known exactly, and the transform sees only the padded
  distinct set;
* the guard fires: under ``jit`` and under ``jvp`` the transform sees the whole
  array, and the tangent in ``q`` of a projector table is a finite difference of
  the concrete route, so the derivative still reaches every entry;
* each entry point that uses it (projectors, atomic orbitals, local potential,
  atomic and core charge, ``Q_ij``) gives on a ``q`` with repeats what the whole
  array gives under ``jit``, to round-off.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat.pseudo import read_upf
from defuqumat.pseudo.augmentation import radial_augmentation_transforms
from defuqumat.pseudo.formfactors import (
    DISTINCT_PAD, atomic_charge_of_g, atomic_form_factors, core_charge_of_g,
    local_potential_of_g, on_distinct, projector_form_factors)

pytestmark = pytest.mark.unit

PSEUDO_DIR = Path(__file__).resolve().parents[1] / "data" / "pseudo"
OMEGA = 1268.0


def _repeated_q():
    """``|G|`` of a hexagonal lattice with a long third axis: shells and ``+-G``."""
    b = np.array([[1.0, -1 / np.sqrt(3), 0], [0, 2 / np.sqrt(3), 0], [0, 0, 0.15]]) * 1.06
    m = np.array([(i, j, k) for i in range(-3, 4) for j in range(-3, 4) for k in range(-12, 13)])
    q = np.sqrt(((m @ b) ** 2).sum(1))
    return q[q < 6.0]


def test_the_gather_puts_each_value_at_its_own_q():
    q = _repeated_q()
    seen = []

    def transform(x):
        seen.append(x.shape)
        return jnp.stack([-x, x * x])  # one rounding each, so exact on any CPU

    out = np.asarray(on_distinct(transform, jnp.asarray(q)))
    distinct = np.unique(q).size
    assert distinct < q.size // 2
    assert seen == [(-(-distinct // DISTINCT_PAD) * DISTINCT_PAD,)]
    np.testing.assert_array_equal(out, np.stack([-q, q * q]))


def test_a_traced_q_takes_the_whole_array():
    q = jnp.asarray(_repeated_q())
    seen = []

    def transform(x):
        seen.append(x.shape)
        return jnp.sin(x)

    jax.jit(lambda x: on_distinct(transform, x))(q)
    _, tangent = jax.jvp(lambda x: on_distinct(transform, x), (q,), (jnp.ones_like(q),))
    assert seen == [q.shape, q.shape]
    np.testing.assert_allclose(tangent, np.cos(np.asarray(q)), rtol=1e-15)


@pytest.fixture(scope="module")
def datasets():
    return {name: read_upf(PSEUDO_DIR / name)
            for name in ("O.pbe-kjpaw.UPF", "Pt.pbe-n-kjpaw_psl.0.1.UPF")}


def _entry_points(p):
    points = {
        "beta": lambda x: projector_form_factors(p, x, OMEGA),
        "chi": lambda x: atomic_form_factors(p, x, OMEGA),
        "rhoat": lambda x: atomic_charge_of_g(p, x, OMEGA),
        "vloc": lambda x: local_potential_of_g(p, x, OMEGA),
        "qrad": lambda x: radial_augmentation_transforms(p, x, OMEGA, 2 * p.lmax + 1),
    }
    if p.has_nlcc:
        points["rhoc"] = lambda x: core_charge_of_g(p, x, OMEGA)
    return points


@pytest.mark.parametrize("name", ["O.pbe-kjpaw.UPF", "Pt.pbe-n-kjpaw_psl.0.1.UPF"])
def test_each_entry_point_matches_the_whole_array(datasets, name):
    q = jnp.asarray(_repeated_q())
    for tag, function in _entry_points(datasets[name]).items():
        distinct = np.asarray(function(q))
        whole = np.asarray(jax.jit(function)(q))  # traced: the whole array
        assert distinct.shape == whole.shape, tag
        # The radial sum is walked in blocks whose size follows nq, so a value
        # may differ in its last bit (1 ulp on 115 of 136626 projector entries
        # of the stand-in slab, P220); never more than that.
        np.testing.assert_allclose(distinct, whole, rtol=0,
                                   atol=4e-16 * np.abs(whole).max(), err_msg=tag)


def test_the_tangent_in_q_reaches_every_entry(datasets):
    p = datasets["O.pbe-kjpaw.UPF"]
    q = jnp.asarray(_repeated_q()) + 0.05  # off q = 0, where f_l is flat
    _, tangent = jax.jvp(lambda x: projector_form_factors(p, x, OMEGA), (q,),
                         (jnp.ones_like(q),))
    h = 1e-5
    difference = (np.asarray(projector_form_factors(p, q + h, OMEGA))
                  - np.asarray(projector_form_factors(p, q - h, OMEGA))) / (2 * h)
    np.testing.assert_allclose(tangent, difference, rtol=0,
                               atol=1e-7 * np.abs(difference).max())
