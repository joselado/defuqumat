"""The frozen-state force and stress, a k-chunk at a time.

``notes/GPU-MEMORY-NEXT.md`` item 3. The force and the stress are ``jax.grad`` of the
frozen energy (:func:`~defuqumat.forces.energy.energy_at`), and a single ``grad``
puts the whole k axis on one tape: every k-point's states, projectors and
per-k tables are live for the backward pass at once, which is the SCF's
whole-set working set coming back after memory mode took it away -- and a
streamed store (a numpy array in host memory) has to cross to the device whole
to be differentiated at all. ``notes/MEMORY-AUDIT.md`` §8 records why the k dial is
inert under reverse mode: a ``lax.map`` stacks every chunk's residuals for the
backward pass.

So the energy is split the way :func:`~defuqumat.forces.spiral.
_split_energy_and_gradient` splits ``dE/dq`` on an augmented spiral:

    E(x) = sum_c E_c(x) + E_glob(x, b(x), rho_s(x), ns(x))

with ``x`` the coordinate -- the positions, or a strain. ``E_c`` is one chunk's
**separable** part: the kinetic energy, the nonlocal and overlap quadratic
forms and the orthonormality term, each a plain sum over k. ``b``, ``rho_s`` and
``ns`` are the raw sums over k that the rest of the energy is a *nonlinear*
function of -- ``becsum``, ``sum_band``'s smooth-grid density and DFT+U's
occupation matrix -- and ``E_glob`` is everything built from them: the local,
Hartree and exchange-correlation energies (with the augmentation charge and the
core charge, both moving with ``x``), PAW's one-centre energy, the Hubbard
energy, Ewald and dispersion. Then

    dE/dx = dE_glob/dx|_(b, rho, ns)
          + sum_c [ dE_c/dx + (dE_glob/db) . db_c/dx + (dE_glob/drho) . drho_c/dx
                    + (dE_glob/dns) . dns_c/dx ]

and the three passes below are its terms: a forward walk for ``b``, ``rho_s``
and ``ns``; one ``value_and_grad`` of ``E_glob`` in all four arguments **at the
whole sums**; and a second walk in which each chunk's ``(E_c, b_c, rho_c,
ns_c)`` is pulled back with cotangent ``(1, g_b, g_rho, g_ns)``. Each walk's
tape is one chunk's, and the global tape has no k axis. It is exact: the
*value* inside every quadratic term is the whole sum and only its derivative is
taken chunk by chunk -- the wedge-sum rule of ``CLAUDE.md`` one level down.
Accumulating per-chunk gradients of ``E_c + E_glob(b_c)`` instead would drop
every cross term between two chunks.

What it costs: the separable part and the three sums are evaluated twice (once
in the forward walk, once under each chunk's ``vjp``), and one chunk's
dispatch per chunk. What it removes is the k axis from every tape.

Every chunk is padded to the same shape with a repeat of one of its own rows at
**zero weight** (:func:`~defuqumat.batching.k_chunks`), so every chunk shares one
compilation and the padding contributes nothing: every piece is linear in the
weights. The compiled functions take the calculation's large fields as
arguments (:data:`~defuqumat.forces.energy.HOISTED_FIELDS`), as the single-pass
gradients do, so no per-k table becomes a constant of the executable, and the
arrays the geometry moves as well (:data:`~defuqumat.forces.energy.
GEOMETRY_FIELDS`), so a relaxation's later steps reuse them, the variable-cell
one included.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from defuqumat.batching import k_chunks
from defuqumat.forces.energy import (
    FrozenState, _kinetic_energy, _norms, _projector_energies,
    _spinor_projector_energies, geometry_compiled, hoisted, reject_potential_only,
    reject_spinor_spiral,
)
from defuqumat.hubbard.energy import hubbard_energy
from defuqumat.scf.potential import total_charge
from defuqumat.parallel import PoolStore, current_pools
from defuqumat.scf.streaming import is_host_store, rows_to_device

__all__ = ["chunked_gradient", "walks_chunks", "wants_chunks"]


def wants_chunks(calculation, state: FrozenState) -> bool:
    """Whether the force and stress should walk the k axis rather than tape it whole.

    Where the state lives in host memory (a streamed store or a k-point
    pool's share, a spin spiral included), and in memory mode wherever the
    chunk is smaller than the k-set, except for a spin spiral on the device.
    Speed mode, in which every validated number before
    2026-10-21 was taken on a CPU, keeps the single pass.
    """
    return walks_chunks(calculation, state.wavefunctions)


def walks_chunks(calculation, wavefunctions) -> bool:
    """:func:`wants_chunks` for a consumer holding the states rather than a :class:`FrozenState`.

    The one rule for every derivative or response that can walk the k axis a
    chunk at a time (:mod:`defuqumat.response.chunked` reads it too), so the
    force, the stress and the field response cannot disagree about when the
    store is too large to take whole.
    """
    nk = calculation.system.kpoints.nk
    if getattr(calculation, "berry_field", None) is not None:
        # ``lelfield``'s ``-E . P`` couples every k-point to its neighbours on
        # the string, so it is not a sum of chunks, and the single pass takes
        # it wherever the states are on the device. On a streamed store the
        # walk takes it: its electronic part does not move with the atoms on a
        # norm-conserving dataset (the only one the field runs on), so the
        # walk carries the ions' part in the global term and adds the
        # electrons' to the energy as a constant (:func:`chunked_gradient`).
        if isinstance(wavefunctions, PoolStore):
            raise NotImplementedError(
                "the force with lelfield on a pooled store is not implemented: "
                "the Berry term needs every k-point of a string at once")
        if calculation.berry_field.augmented and is_host_store(wavefunctions):
            raise NotImplementedError(
                "the force with lelfield on an ultrasoft or PAW dataset with a "
                "streamed store is not implemented: the electrons' half of the "
                "field's term moves with the atoms there (forces_us_efield)")
        if getattr(calculation, "spiral", False) and is_host_store(wavefunctions):
            # The walk of a spiral is measured without the field
            # (``notes/incompat/spiral-at-rows.md``); the field's electrons on
            # a spiral's two spheres from a streamed store are not.
            raise NotImplementedError(
                "the force with lelfield on a spin spiral with a streamed store "
                "is not implemented: the k-chunked walk of a spiral is measured "
                "without the field; with the states on the device the single "
                "pass takes it")
        if getattr(calculation.berry_field, "spin_orbit", False) and is_host_store(
                wavefunctions):
            raise NotImplementedError(
                "the force with lelfield and spin-orbit coupling on a streamed store "
                "is not implemented: the spin-orbit field and its forces are measured "
                "against pw.x with the whole store in memory only")
        return is_host_store(wavefunctions)
    if is_host_store(wavefunctions) or isinstance(wavefunctions, PoolStore):
        # A k-point pool's share is walked as the pool's own rows. A spiral
        # walks too: ``at_rows`` pairs each state row with its basis rows
        # ``ik`` and ``nk + ik`` (``notes/incompat/spiral-at-rows.md``).
        return True
    if getattr(calculation, "spiral", False):
        # **On the device a spiral keeps the single pass**, the route its
        # forces and stresses were checked on against the supercell (I20, I21,
        # P193). The walk gives the same numbers to round-off (measured on a
        # host store, ``notes/incompat/spiral-at-rows.md``); sending a device
        # store down it in memory mode is a change of default not yet made.
        return False
    batch = calculation.k_batch
    return (calculation.memory_mode == "memory" and batch is not None
            and batch < nk)


def _move(calculation, kind: str, x):
    if kind == "positions":
        return calculation.at_positions(x)
    return calculation.at_strain(x)


def _separable(moved, psi, weights, eigenvalues, rows):
    """``(E_c, b_c, rho_c, ns_c)``: one chunk's separable energy and its raw sums.

    The same expressions :func:`~defuqumat.forces.energy.energy_at` writes, on the
    chunk's rows of every per-k table. ``b_c`` is ``()`` on a norm-conserving
    run and ``ns_c`` is ``None`` without DFT+U, which keeps the pytree the
    global function is differentiated in stable.
    """
    gamma_only = bool(getattr(moved, "gamma_only", False))
    vkb = moved.projectors_at(rows)
    if moved.noncolin:
        kinetic = _kinetic_energy(psi, moved.state_kinetic[rows], weights)
        nonlocal_, overlap = _spinor_projector_energies(
            psi, vkb, moved.dvan_so, moved.qq_so, weights, eigenvalues,
            spiral=bool(moved.spiral))
    else:
        kinetic = _kinetic_energy(psi, moved.kinetic[rows], weights, gamma_only)
        nonlocal_, overlap = _projector_energies(
            psi, vkb, moved.projectors.dij, moved.projectors.qq, weights,
            eigenvalues, gamma_only)
    norm = jnp.sum(weights * eigenvalues * (_norms(psi, gamma_only) - 1.0))
    energy = kinetic + nonlocal_ - overlap - norm
    becsum_ = moved.becsum(psi, weights, rows=rows, symmetrize=False)
    rho = moved.smooth_density(psi, weights, rows=rows)
    ns = (moved.occupation_matrix(psi, weights, rows=rows, symmetrize=False)
          if moved.is_hubbard else None)
    return energy, becsum_, rho, ns


def _global(moved, becsum_, rho_smooth, ns):
    """Everything in the energy that is a nonlinear function of the whole sums."""
    finished = moved.finish_becsum(becsum_) if becsum_ else becsum_
    rho = moved.finish_density(rho_smooth, finished)
    potential = moved.potential(rho)
    epaw, _ = moved.onecenter(finished)
    volume = moved.system.cell.volume
    local = volume / rho[0].size * jnp.sum(moved.vltot * total_charge(rho))
    energy = (local + potential.ehart + potential.etxc + potential.e_sawtooth
              + epaw + moved.ewald + moved.dispersion)
    field = getattr(moved, "berry_field", None)
    if field is not None:
        # ``lelfield``'s ions, ``-E (ion_pol + acc)``; its electrons are added on
        # the host by :func:`chunked_gradient`, being constant in ``x`` here.
        energy = energy + field.ionic_enthalpy(moved.system.structure.positions)
    if ns is not None:
        energy = energy + hubbard_energy(
            moved.finish_occupation_matrix(ns), moved.hubbard_coefficients)
    return energy


def _rows_of(array, rows):
    """One chunk of a ``(nspin, nk, ...)`` state array on the device.

    A host array crosses as a view of its rows wherever they are a run, which
    is every chunk but a padded last one (:func:`~defuqumat.scf.streaming.
    rows_to_device`); a device array is indexed where it is.
    """
    if isinstance(array, np.ndarray):
        return rows_to_device(array, rows)
    return jnp.asarray(array)[:, jnp.asarray(rows)]


def _chunk(state: FrozenState, rows, live, positions=None, weights=None):
    """``psi``, the weights with the padding zeroed, and the eigenvalues of one chunk.

    ``rows`` are global k indices; ``positions``, for a k-point pool's
    :class:`~defuqumat.parallel.PoolStore`, are where those rows sit in the
    pool's own store. ``weights`` is ``state.weights`` already on the host,
    which a walk converts once rather than once per chunk.
    """
    weights = np.array((state.weights if weights is None else weights)[:, rows])
    weights[:, live:] = 0.0
    store = state.wavefunctions
    psi = (_rows_of(store.array, positions) if isinstance(store, PoolStore)
           else _rows_of(store, rows))
    return (psi, jnp.asarray(weights),
            jnp.asarray(np.asarray(state.eigenvalues)[:, rows]))


def _add(total, part):
    return part if total is None else jax.tree_util.tree_map(jnp.add, total, part)


def _compiled(calculation, kind: str) -> tuple:
    """``(passes, geometry)``: the three compiled passes for ``calculation``, and their geometry.

    **Built once a run and inherited by every geometry**, the single-pass
    gradients' rule (:func:`~defuqumat.forces.energy.geometry_compiled`). The
    passes take the coordinate ``x``, the large fields
    (:data:`~defuqumat.forces.energy.HOISTED_FIELDS`), the arrays every geometry
    carries (:data:`~defuqumat.forces.energy.GEOMETRY_FIELDS`) and one chunk's
    rows as arguments, so a calculation moved by ``at_positions`` or
    ``at_cell`` reuses them whenever the key of what they still close over
    matches. The force's passes used to be inherited only through
    ``at_positions`` and the stress's keyed on the calculation itself, so a
    variable-cell relaxation compiled both again at every step.
    """
    store, geometry = geometry_compiled(calculation, "_chunked_gradient",
                                        lambda key: {"key": key})
    if kind in store:
        return store[kind], geometry
    key = store["key"]

    def local(big, geometry, rowset):
        """The calculation on one chunk's k-points, from traced leaves."""
        return with_rows(key.rebuild(geometry, big), rowset)

    def sums(x, big, geometry, rowset, psi, weights, eigenvalues):
        moved = _move(local(big, geometry, rowset), kind, x)
        return _separable(moved, psi, weights, eigenvalues, _all(psi))[1:]

    def whole(x, big, geometry, rowset, becsum_, rho, ns):
        moved = _move(local(big, geometry, rowset), kind, x)
        return _global(moved, becsum_, rho, ns)

    def pull(x, big, geometry, rowset, psi, weights, eigenvalues, cotangent):
        (energy, *parts), back = jax.vjp(
            lambda x: _separable(_move(local(big, geometry, rowset), kind, x),
                                 psi, weights, eigenvalues, _all(psi)),
            x,
        )
        (slope,) = back((jnp.ones_like(energy), *cotangent))
        return energy, slope

    passes = {
        "sums": jax.jit(sums),
        "global": jax.jit(jax.value_and_grad(whole, argnums=(0, 4, 5, 6))),
        "pull": jax.jit(pull),
    }
    store[kind] = passes
    return passes, geometry


def chunked_gradient(calculation, state: FrozenState, kind: str, x,
                     k_batch: int | None = None, pools=None):
    """``(E, dE/dx)`` at ``x``, the k axis walked ``k_batch`` at a time.

    ``k_batch`` defaults to the calculation's own chunk.

    **Under k-point pools** (a :class:`~defuqumat.parallel.PoolStore` state) each
    pool walks its own rows: the forward walk's raw sums are all-reduced
    before the global terms are evaluated at them, every pool evaluates those
    terms identically, the pull-back walk's separable energy and gradient are
    all-reduced, and the global gradient is added once, after the reduction --
    so no k-independent term is counted once per pool.

    ``kind`` is ``"positions"`` (``x`` the ``(nat, 3)`` positions, for the
    force) or ``"strain"`` (``x`` the ``(3, 3)`` strain, for the stress). The
    energy is :func:`~defuqumat.forces.energy.energy_at`'s at the moved
    calculation, to round-off -- only the order of the sums over k differs.
    """
    # The refusals :func:`~defuqumat.forces.energy.energy_at` makes, since this
    # route does not pass through it.
    reject_potential_only(calculation)
    if calculation.noncolin:
        reject_spinor_spiral(calculation)
    passes, geometry = _compiled(calculation, kind)
    big = hoisted(calculation)
    nk = calculation.system.kpoints.nk
    batch = (calculation.k_batch if k_batch is None else k_batch) or nk
    store = state.wavefunctions
    pooled = isinstance(store, PoolStore)
    if pooled:
        pools = current_pools() if pools is None else pools
        chunks = [(store.rows[positions], live, positions)
                  for positions, live in k_chunks(len(store.rows), batch)]
    else:
        chunks = [(rows, live, None) for rows, live in k_chunks(nk, batch)]
    # On the host once for both walks, where each chunk used to fetch its own.
    host_weights = np.asarray(state.weights)

    def rowset(rows):
        # The force and the stress are the walks measured on a spiral's doubled
        # basis list (``notes/incompat/spiral-at-rows.md``), so they opt in.
        return row_leaves(calculation, rows, spiral=True)

    becsum_ = rho = ns = None
    for rows, live, positions in chunks:
        psi, weights, eigenvalues = _chunk(state, rows, live, positions,
                                           host_weights)
        part = passes["sums"](x, big, geometry, rowset(rows), psi,
                              weights, eigenvalues)
        becsum_, rho, ns = (_add(becsum_, part[0]), _add(rho, part[1]),
                            _add(ns, part[2]))
    if pooled:
        becsum_, rho, ns = pools.allreduce_sum((becsum_, rho, ns))

    # The global terms read nothing with a k index; any one chunk's rows stand
    # in, so that the moved calculation's per-k rebuilds are one chunk's.
    e_glob, (g_x, g_b, g_rho, g_ns) = passes["global"](
        x, big, geometry, rowset(chunks[0][0]), becsum_, rho, ns)
    separable = 0.0
    pulled = jnp.zeros_like(g_x)
    for rows, live, positions in chunks:
        psi, weights, eigenvalues = _chunk(state, rows, live, positions,
                                           host_weights)
        value, slope = passes["pull"](x, big, geometry, rowset(rows),
                                      psi, weights, eigenvalues,
                                      (g_b, g_rho, g_ns))
        separable = separable + value
        pulled = pulled + slope
    if pooled:
        separable, pulled = pools.allreduce_sum((jnp.asarray(separable), pulled))
    field = getattr(calculation, "berry_field", None)
    if field is not None and field.active:
        # ``-E el_pol``, the electrons' half of the field's term: a phase of
        # the frozen states, walked a chunk at a time, with no position in it.
        separable = separable - field.efield * field.electronic_dipole(store)
    return e_glob + state.entropy + separable, g_x + pulled


def _tangent_compiled(calculation, kind: str) -> tuple:
    """``(passes, geometry)`` of :func:`chunked_gradient_tangent`, cached beside
    :func:`_compiled`'s under the same key."""
    _compiled(calculation, kind)
    store, geometry = geometry_compiled(calculation, "_chunked_gradient",
                                        lambda key: {"key": key})
    name = "tangent-" + kind
    if name in store:
        return store[name], geometry
    key = store["key"]

    def local(big, geometry, rowset):
        return with_rows(key.rebuild(geometry, big), rowset)

    def embed(psi, dpsi):
        """A tangent over the first bands, widened to every band with zeros."""
        return jnp.zeros_like(psi).at[:, :, :dpsi.shape[2]].set(dpsi)

    def forward(x, dx, big, geometry, rowset, psi, weights, eigenvalues, dpsi):
        """The chunk's raw sums and their tangent along ``(dx, dpsi)``."""
        return jax.jvp(
            lambda y, states: _separable(_move(local(big, geometry, rowset), kind, y),
                                         states, weights, eigenvalues,
                                         _all(states))[1:],
            (x, psi), (dx, embed(psi, dpsi)))

    def global_(x, dx, big, geometry, rowset, sums, dsums):
        """``(grad, d grad)`` of the whole-cell terms in ``(x, b, rho, ns)``."""
        gradient = jax.grad(
            lambda y, b, rho, ns: _global(_move(local(big, geometry, rowset), kind, y),
                                          b, rho, ns),
            argnums=(0, 1, 2, 3))
        return jax.jvp(gradient, (x,) + tuple(sums), (dx,) + tuple(dsums))

    def pull(x, dx, big, geometry, rowset, psi, weights, eigenvalues, dpsi, cotangent,
             dcotangent):
        """The ``jvp`` of the chunk's pull-back ``d/dx [E_c + g . sums_c]``
        along ``(dx, dpsi, dg)``."""
        def slope(y, states, g):
            g_b, g_rho, g_ns = g

            def energy(z):
                value, b, rho, ns = _separable(
                    _move(local(big, geometry, rowset), kind, z), states, weights,
                    eigenvalues, _all(states))
                coupled = jnp.sum(g_rho * rho) + sum(
                    jnp.sum(gb * part) for gb, part in zip(g_b, b)
                    if part is not None)
                if ns is not None:
                    coupled = coupled + jnp.sum(g_ns * ns)
                return value + coupled
            return jax.grad(energy)(y)

        return jax.jvp(slope, (x, psi, cotangent),
                       (dx, embed(psi, dpsi), dcotangent))[1]

    passes = {"forward": jax.jit(forward), "global": jax.jit(global_),
              "pull": jax.jit(pull)}
    store[name] = passes
    return passes, geometry


def chunked_gradient_tangent(calculation, state: FrozenState, kind: str, x, dx,
                             dstates, k_batch: int | None = None):
    """``d/dt [dE/dx](x + t dx, psi + t dstates)``, the k axis walked.

    :func:`chunked_gradient`'s split differentiated once more: a forward walk
    for the raw sums and their tangent, one ``jvp`` of the whole-cell terms'
    gradient at the whole sums, and a walk whose ``jvp`` of each chunk's
    pull-back carries the coordinate, the states and the global cotangent. It is
    what the elastic constants are with ``kind = "strain"`` and the strain
    response's ``dpsi`` as ``dstates`` (:func:`~defuqumat.response.elastic.
    elastic_constants`), with the energy's diagonal constraint, as there.

    ``dstates`` is ``(nspin, nk, nocc, ndim)``, the first ``nocc`` bands' tangent
    (a host store or a device array); the rest of the bands have none.
    """
    reject_potential_only(calculation)
    passes, geometry = _tangent_compiled(calculation, kind)
    big = hoisted(calculation)
    nk = calculation.system.kpoints.nk
    batch = (calculation.k_batch if k_batch is None else k_batch) or nk
    chunks = list(k_chunks(nk, batch))
    host_weights = np.asarray(state.weights)
    sums = dsums = None
    for rows, live in chunks:
        psi, weights, eigenvalues = _chunk(state, rows, live, weights=host_weights)
        value, tangent = passes["forward"](
            x, dx, big, geometry, row_leaves(calculation, rows), psi, weights,
            eigenvalues, _rows_of(dstates, rows))
        sums, dsums = _add(sums, value), _add(dsums, tangent)
    gradient, dgradient = passes["global"](
        x, dx, big, geometry, row_leaves(calculation, chunks[0][0]), sums, dsums)
    column = dgradient[0]
    for rows, live in chunks:
        psi, weights, eigenvalues = _chunk(state, rows, live, weights=host_weights)
        column = column + passes["pull"](
            x, dx, big, geometry, row_leaves(calculation, rows), psi, weights,
            eigenvalues, _rows_of(dstates, rows), tuple(gradient[1:]),
            tuple(dgradient[1:]))
    return column


#: The :class:`~defuqumat.scf.driver.Calculation` attributes that carry a k
#: index -- what :meth:`~defuqumat.scf.driver.Calculation.at_rows` slices. Inside
#: the compiled passes they are replaced by one chunk's rows, passed as traced
#: leaves, so that ``at_positions`` and ``at_strain`` rebuild the projector
#: core, ``|k+G|^2`` and ``wfcU`` for the chunk's k-points only. Without it
#: every chunk's backward pass rebuilt every k-point's core -- measured on the
#: GTX 1060, eight-atom silicon at 64 k-points: the chunked stress 16x slower
#: than the single pass and its peak still growing with the mesh.
#: ``system`` stands for its k-point list alone: the rest of it (the cell, the
#: structure's static bookkeeping) must stay what the passes closed over.
ROW_FIELDS = ("system", "basis", "basis_kpoints", "_kcrystal", "kinetic",
              "fft_index", "fft_index_minus", "kplusg", "sticks",
              "projector_core", "projectors", "wfcU")


def row_leaves(calculation, rows, *, spiral: bool = False) -> tuple:
    """One chunk's k-indexed attributes, from ``calculation.at_rows(rows)``.

    The plane-wave spheres' ``npw`` is host bookkeeping kept as a *static*
    field; nothing in the passes reads it and a per-chunk value would compile
    the passes once per chunk, so it is dropped here.

    **A spin spiral is refused unless the caller passes** ``spiral = True``.
    ``at_rows`` pairs each state row of a spiral with its two basis rows
    (``k + q/2``, ``k - q/2``), and the walks measured on that layout are the
    force's and the stress's (:func:`chunked_gradient`,
    ``notes/incompat/spiral-at-rows.md``). Every other walk built on this --
    the responses, the elastic constants, the susceptibilities -- refuses a
    spiral at its own door, and this keeps a walk that forgot to from running
    on a layout nobody checked it against.
    """
    if getattr(calculation, "spiral", False) and not spiral:
        raise NotImplementedError(
            "a k-chunked walk of a spin spiral is implemented for the force and "
            "the stress only: at_rows pairs each state row with its two basis "
            "rows (k + q/2, k - q/2), and this walk was not measured on that "
            "layout")
    return leaves_of(calculation.at_rows(rows))


def leaves_of(sub) -> tuple:
    """:func:`row_leaves` of a chunk already cut, ``sub = calculation.at_rows(rows)``.

    For a walk that needs ``sub`` itself as well (the KPM conductivity's
    restricted Hamiltonians and orbitals), so ``at_rows`` runs once a chunk.
    ``sub`` is not changed: the host-side ``npw`` is dropped on a copy.
    """
    import copy
    import dataclasses

    leaves = copy.copy(sub)
    planewaves = dataclasses.replace(sub.basis.planewaves, npw=())
    leaves.basis = eqx.tree_at(lambda basis: basis.planewaves, sub.basis, planewaves)
    leaves._kcrystal = jnp.asarray(sub._kcrystal)
    return tuple(leaves.system.kpoints if name == "system" else getattr(leaves, name)
                 for name in ROW_FIELDS)


def with_rows(calculation, leaves):
    """``calculation`` carrying one chunk's k-indexed attributes (:func:`row_leaves`)."""
    import copy

    here = copy.copy(calculation)
    for name, value in zip(ROW_FIELDS, leaves):
        if name == "system":
            value = eqx.tree_at(lambda system: system.kpoints, here.system, value)
        setattr(here, name, value)
    # The chunk's projectors are its own rows, stored whole (``at_rows``); a
    # k-point pool's row list indexes the whole set and must not follow them.
    here.projector_rows = None
    return here


def _all(psi):
    """Every k-point of a chunk, as the rows of its own row-subset calculation."""
    return jnp.arange(psi.shape[1])
