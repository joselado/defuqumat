"""``run_exchange``: the exchange ``J_ij`` from one collinear state, by the magnetic force theorem.

The two spin channels of a converged ``nspin = 2`` run are wannierised on the same trial
orbitals, projection only, and read as one spinor model. An atom turns its onsite block
``Delta_a = H^up_aa(0) - H^dn_aa(0)``, every element of ``H^up - H^dn`` between it and a
ligand and half of every element between it and another site (``vertex="bond"``, the
default), or its onsite block alone (``vertex="onsite"``, the convention of the papers).
The second derivative of the band energy plus the smearing term when two atoms turn is the
exchange
(:mod:`defuqumat.wannier.exchange`, which holds the formula, its conventions and the
references). The convention is that of ``SublatticeExchange``:

    E = E_0 - sum_pairs J_ij e_i . e_j,      unit vectors, each pair once, Ry,

so a positive ``J`` is ferromagnetic. ``J_ab(R)`` couples atom ``a`` of the home cell to
atom ``b`` of the cell ``R`` (crystal coordinates); a flat spiral whose atom ``(a, R)``
points at ``phi_a - 2 pi q . R`` has the energy per cell
``E_0 - (1/2) sum_ab Re[exp(-i (phi_b - phi_a)) J'_ab(q)]``, ``J'_ab(q) = sum_R
exp(2 pi i q . R) J_ab(R)`` without the ``a = b``, ``R = 0`` term.

**What the model assumes, and the numbers that measure it.** The model treats the up and
the down function of one trial orbital as one orbital, and it fixes by a choice of vertex
which elements of ``H^up - H^dn`` turn with an atom; the rest stays along ``z``. On FeO the
elements between Fe and O carry -151 meV per Fe of the torque against 84 meV of bonds, so
``J`` depends on that choice, and the result warns (the ligand share). Nothing inside the
model sees either assumption, so a run reports
and bounds three numbers: the band distance per channel (``eta_2`` off the mesh against
a fixed-density solve, and the occupied states on the mesh against the run's), the
distance of the overlap ``S_mn(R) = <w^up_m0|S|w^dn_nR>`` from the identity on each site,
weighted by ``Delta``, and the norm of the spin splitting outside the onsite blocks of the
sites against theirs. A run above a bound in force is :class:`ExchangeBasisError`; there
is no flag that skips it, and the bounds in force are on the result. Before any of
them, each set's projection must have full rank (``WannierFunctions.projection_rank``
against ``min_projection_rank``): otherwise the Loewdin step takes a direction from the
noise of the solve. On FeO only the band
distance separated the bases that must be refused from the recipe, so it is the one bound
in force by default; the overlap and the splitting are reported, and bounded when a bound
is given. A fourth number, the closure (:mod:`defuqumat.wannier.exchange`), is reported
without a bound.

**Refused** (:func:`require_an_exchange_regime`, before any state is solved): a spin
spiral, spin-orbit coupling, a noncollinear reference, ``nspin = 1``, a constrained moment
or an applied field, ``use_spinflip``, ``projections = "auto"`` or ``"scdm"``, two
Fermi levels, a state held by a constraint on the occupation matrix (``TENSOR_MOMENTS`` or
``Calculator.with_orbital_constraint``), and a minimised basis (``num_iter > 0``) unless
``accept_minimisation=True``. Passed through: PAW and the full ``U`` with a ``J`` run
(``Delta`` holds whatever is in ``H^up - H^dn``, ``S`` its augmentation), and are not
measured.

**Memory.** Two state sets live together while the overlap is built, each
``N_k (n_solve + 4) n_pw`` complex numbers (the states the Wannier step keeps) plus its
projectors ``N_k n_pw n_kb`` for an augmented dataset. FeO at 4x4x4: 64 k-points,
``num_bands = 24`` so 28 kept bands, about 760 plane waves, so 44 MB of states for the two
sets, and about 40 MB of projectors per set beside them, so about 125 MB in all. They are
dropped before the sum. The sum is that of
:func:`~defuqumat.wannier.exchange.exchange_sum`. Neither ``pw.x`` nor Elk has this; the
cost is the two Wannier runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from defuqumat.units import BOHR_TO_ANGSTROM, RY_TO_EV
from defuqumat.wannier.exchange import (
    ExchangeSum,
    block_moments,
    exchange_sum,
    fermi_level_for_count,
    home_gauge,
    occupations,
    orbital_table,
    real_space,
)

__all__ = ["ExchangeBasisError", "ExchangeResult", "LuttingerTisza", "exchange_from_wannier",
           "exchange_result", "require_an_exchange_regime", "run_exchange", "spin_overlap"]

#: The bounds in force by default; ``notes/spin-orbital/stage5/RECORD.md`` has what FeO
#: measured against them. ``eta_2`` separates: 0.0084 to 0.0140 eV for the recipe on three
#: states, 0.087 eV for d and p frozen in the gap. The overlap distance and the splitting
#: outside the sites do not: by the rule of the design (the accepted and the refused
#: bases more than a factor 4 apart) neither carries a refusal, so both are reported and
#: bounded only when a bound is given (``None``: no bound).
MAX_BAND_DISTANCE = 0.03      # eV, eta_2 off the mesh
MAX_OCCUPIED_MISMATCH = 1.0e-8  # Ry, the occupied states on the mesh
MAX_OVERLAP_DISTANCE = None   # FeO: 0.0046 to 0.0051 accepted, 0.0059 to 0.0201 refused
MAX_OFFSITE_SPLITTING = None  # FeO: 0.057 to 0.087 for both; nickel 0.43
MIN_MOMENT = 0.05
#: ``max |Im J(R)|`` against ``max |J|``: the antisymmetric part a model with
#: complex ``H(R)`` can carry, which a collinear run without spin-orbit coupling has not.
MAX_IMAGINARY = 1.0e-6
#: ``s_min / s_max`` of the projection on the kept bands (``WannierFunctions.projection_rank``):
#: below it the Loewdin step takes a direction from the noise of the solve. Held silicon
#: measured 2e-7 and below where the rank is missing and 1.3e-2 and above where it is not
#: (REVIEW-FIXES.md, finding 1); the FeO runs of record are in the fix log of REVIEW.md.
MIN_PROJECTION_RANK = 1.0e-4
_WIDTHS_ABOVE_LEVEL = 5.0  # widths sigma: the occupied states are compared up to E_F + 5 sigma


class ExchangeBasisError(ValueError):
    """The Wannier basis does not hold the assumptions of the model, by a measured number."""


@dataclass(frozen=True)
class LuttingerTisza:
    """The largest eigenvalue of ``J'(q)`` over a mesh, Ry.

    ``q`` (crystal), ``value`` and ``vector`` (one complex amplitude per site, in the
    language of the moments: the reference state is ``signs`` at ``q = 0``). The energy
    per cell of any flat spiral is at least ``bound = -(n_s/2) value`` above ``E_0``;
    it is reached only when every amplitude has the same modulus, ``is_exact``, read as
    ``spread`` (the largest minus the smallest modulus of the normalised vector) below
    ``1e-3``, so that two sublattices equal up to a small numerical difference count as
    equal; the spread is on the result to judge by. ``multiplicity`` is
    the degeneracy of the largest eigenvalue at its ``q`` (to ``1e-8`` relative); above
    one, ``vector`` is one member of the multiplet and another combination may have
    equal moduli, so ``is_exact = False`` is then not a statement about the multiplet.
    ``reference`` is ``s^T J'(0) s / n_s``: a ``value`` above it says that the
    theorem finds the reference unstable.
    """

    q: np.ndarray
    value: float
    vector: np.ndarray
    is_exact: bool
    reference: float
    bound: float
    spread: float = 0.0
    multiplicity: int = 1


@dataclass(frozen=True)
class ExchangeResult:
    """The exchange of the force theorem, Ry and bohr (``*_mev`` and ``*_angstrom``).

    ``sites`` are the atoms that turn (0-based), with ``signs`` ``s_a``, ``moments``
    ``Tr (rho^up - rho^dn)_aa`` of the model and ``site_energy`` ``M_a``. ``couplings``
    is ``J_ab(R)`` on the cells ``grid`` of the Born-von Karman supercell of the mesh,
    ``(nR, ns, ns)``, real, with the ``a = b``, ``R = 0`` term moved to ``self_term``;
    ``imaginary`` is ``max |Im J(R)|`` before the real part was taken. ``jq_mesh`` is
    ``J'_ab(q)`` at ``qpoints``. :meth:`bonds`, :meth:`shells`, :meth:`jq`,
    :meth:`along`, :meth:`luttinger_tisza` and :meth:`orbital_resolved` read them.

    The acceptance numbers and the bounds in force: ``band_distance`` (per channel,
    eV), ``occupied_mismatch`` (Ry), ``overlap_distance`` (per site, with
    ``overlap_functions`` per function), ``offsite_splitting`` (total, ligand blocks,
    between atoms), ``closure`` (per site: what the sites turn, the ligand blocks and the
    rest, each as a fraction of ``-M_a``; they add up to one) and
    ``ligands`` (per atom with functions that does not turn).
    """

    sites: tuple
    signs: np.ndarray
    moments: np.ndarray
    site_energy: np.ndarray
    self_term: np.ndarray
    divisions: tuple
    grid: np.ndarray
    qpoints: np.ndarray
    jq_mesh: np.ndarray
    couplings: np.ndarray
    imaginary: float
    positions: np.ndarray
    lattice: np.ndarray
    fermi_energy: float
    degauss: float
    smearing: str | None
    nelec: float
    band_distance: tuple = (np.nan, np.nan)
    occupied_mismatch: float = np.nan
    overlap_distance: np.ndarray | None = None
    overlap_functions: dict = field(default_factory=dict, repr=False)
    offsite_splitting: dict = field(default_factory=dict)
    closure: np.ndarray | None = None
    ligands: dict = field(default_factory=dict)
    bounds: dict = field(default_factory=dict)
    band_check_points: np.ndarray | None = field(default=None, repr=False)
    model: ExchangeSum | None = field(default=None, repr=False)
    bond_rows: tuple = field(default=(), repr=False)

    @property
    def vertex(self) -> str | None:
        """What an atom turns: ``"bond"`` or ``"onsite"``; ``None`` for a result that
        holds no model."""
        return self.model.vertex if self.model is not None else None

    def torque_balance(self) -> dict:
        """Per site, Ry: the curvature of one block turned alone, ``-M_a - X_aa(R=0)``,
        the same from the bonds, ``sum_j J_ij s_i s_j``, and their difference, the
        ``remainder``: the coupling of the site to the part of ``H_up - H_dn`` that no
        site turns (the elements between two ligands under the bond vertex, every element
        between atoms under the onsite vertex). The three satisfy ``one_block = bonds +
        remainder`` identically."""
        minus_m = -np.asarray(self.site_energy)
        jq0 = self.jq_mesh[int(np.flatnonzero(~np.any(self.grid, axis=1))[0])].real
        s = np.asarray(self.signs, dtype=float)
        bonds = s * (jq0 @ s)
        if self.model is not None:
            remainder = self.model.closure[:, 1] + self.model.closure[:, 2]
        else:
            remainder = minus_m * (self.closure[:, 1] + self.closure[:, 2])
        return {"one_block": minus_m - self.self_term, "bonds": bonds,
                "remainder": remainder}

    # -- units ------------------------------------------------------------------

    @property
    def couplings_mev(self) -> np.ndarray:
        return self.couplings * RY_TO_EV * 1.0e3

    @property
    def jq_mesh_mev(self) -> np.ndarray:
        return self.jq_mesh * RY_TO_EV * 1.0e3

    def _site(self, atom) -> int:
        try:
            return self.sites.index(int(atom))
        except ValueError:
            raise ValueError(f"atom {atom} is not a site; the sites are {list(self.sites)}") from None

    # -- bonds ------------------------------------------------------------------

    def bonds(self, rmax: float | None = None) -> list:
        """One row per pair, ``(a, b, R, vector, length, J, folded)``, sorted by length.

        ``(a, b, R)`` is the canonical member of ``(a, b, R)`` and ``(b, a, -R)`` as in
        :func:`~defuqumat.workflows.spiral.sublattice_exchange`, with ``a``, ``b`` atoms
        and the vector (bohr, cartesian) that of the image of the cell nearest in length
        over the translations of the supercell. A value whose nearest image is not
        unique is shared among the tied images (``folded``): the mesh does not resolve
        a bond longer than half the supercell. ``rmax`` in bohr.
        """
        rows = list(self.bond_rows)
        if rmax is not None:
            rows = [r for r in rows if r[4] <= rmax + 1.0e-9]
        return rows

    def shells(self, tol: float = 1.0e-4) -> list:
        """The bonds grouped by length (``tol`` bohr): ``(length, mean J, spread, rows)``;
        a spread is how an order split a shell."""
        groups = []
        for row in self.bond_rows:
            if groups and abs(row[4] - groups[-1][0][4]) < tol:
                groups[-1].append(row)
            else:
                groups.append([row])
        out = []
        for g in groups:
            values = np.array([r[5] for r in g])
            out.append((float(np.mean([r[4] for r in g])), float(values.mean()),
                        float(values.max() - values.min()), g))
        return out

    # -- J(q) -------------------------------------------------------------------

    def jq(self, points) -> np.ndarray:
        """``J'_ab(q) = sum_R exp(2 pi i q . R) J_ab(R)`` over the bonds, ``(nq, ns, ns)``
        Hermitian, Ry: exact on the mesh, a Fourier interpolation between its points."""
        q = np.atleast_2d(np.asarray(points, dtype=float))
        ns = len(self.sites)
        out = np.zeros((len(q), ns, ns), dtype=complex)
        for a, b, r, _, _, j, _ in self.bond_rows:
            ia, ib = self._site(a), self._site(b)
            phase = np.exp(2j * np.pi * (q @ np.asarray(r, dtype=float)))
            out[:, ia, ib] += phase * j
            out[:, ib, ia] += phase.conj() * j
        return out

    def along(self, path, n: int = 50):
        """``(points, J'(q))`` on straight segments through the crystal ``path`` points,
        ``n`` points per segment."""
        path = np.asarray(path, dtype=float)
        points = [path[0]]
        for start, end in zip(path[:-1], path[1:]):
            for t in np.linspace(0.0, 1.0, n + 1)[1:]:
                points.append(start + t * (end - start))
        points = np.array(points)
        return points, self.jq(points)

    def luttinger_tisza(self, divisions=None) -> LuttingerTisza:
        """The largest eigenvalue of ``J'(q)`` over the mesh of the run, or over a mesh
        of ``divisions`` through :meth:`jq`."""
        if divisions is None:
            q, jq = self.qpoints, self.jq_mesh
        else:
            div = np.asarray(divisions)
            grid = np.stack(np.meshgrid(*[np.arange(n) for n in div], indexing="ij"),
                            axis=-1).reshape(-1, 3)
            q = grid / div
            jq = self.jq(q)
        values, vectors = np.linalg.eigh(jq)
        iq, ib = np.unravel_index(np.argmax(values), values.shape)
        vector = vectors[iq][:, ib]
        moduli = np.abs(vector)
        ns = len(self.sites)
        s = np.asarray(self.signs, dtype=float)
        zero = int(np.argmin(np.linalg.norm(q - np.rint(q), axis=1)))
        reference = float((s @ self.jq(q[zero])[0] @ s).real / ns)
        spread = float(moduli.max() - moduli.min())
        top = float(values[iq, ib])
        multiplicity = int(np.sum(np.abs(values[iq] - top) <= 1.0e-8 * max(abs(top), 1e-300)))
        return LuttingerTisza(q=q[iq], value=top, vector=vector,
                              is_exact=bool(spread < 1.0e-3), reference=reference,
                              bound=-0.5 * ns * top, spread=spread, multiplicity=multiplicity)

    # -- orbitals ---------------------------------------------------------------

    def orbital_resolved(self, a, b, R, contraction: str = "symmetric", basis="wannier"):
        """The ``(n_a, n_b)`` real table of ``J_ab(R)`` over the functions of the two atoms.

        It sums to ``J_ab(R)`` (with the self term for ``a = b``, ``R = 0``). The
        contraction of the four orbital indices is named: ``"up"`` keeps the indices of
        the up eigenvectors (arXiv:1710.07533, Eq. A.3), ``"down"`` those of the down
        ones, ``"symmetric"`` (default) their mean, which does not depend on which channel
        is called up. ``basis`` is ``"wannier"`` (the functions as they are, in the order
        of ``OnsiteBlock``), ``"delta"`` (the eigenvectors of ``Delta`` on each atom, where
        the three contractions agree), or a pair of unitaries. **The resolution depends on
        the contraction and on the basis**; only the sum does not. In the ``"delta"``
        basis a degenerate multiplet of ``Delta`` (the eg doublets of FeO) has no
        preferred members: the eigensolver returns any rotation inside it, so only the
        sum of the rows (or columns) over the multiplet is defined (rule D4).
        """
        if self.model is None:
            raise ValueError("this result holds no model to resolve")
        ia, ib = self._site(a), self._site(b)
        if isinstance(basis, str):
            if basis == "wannier":
                rotations = None
            elif basis == "delta":
                rotations = (np.linalg.eigh(self.model.deltas[ia])[1],
                             np.linalg.eigh(self.model.deltas[ib])[1])
            else:
                raise ValueError(f"basis must be 'wannier', 'delta' or two unitaries, not {basis!r}")
        else:
            rotations = basis
        table = orbital_table(self.model, ia, ib, R, contraction, rotations)
        return self.signs[ia] * self.signs[ib] * table.real

    # -- output -----------------------------------------------------------------

    def write(self, path) -> None:
        """The bonds as a text table: atoms (1-based), R, vector (A), length (A), J (meV)."""
        lines = ["# J of E = E0 - sum_pairs J e_i.e_j, each pair once, unit vectors; meV",
                 f"# vertex: {self.vertex if self.vertex is not None else 'not recorded'}"]
        if self.model is not None:
            balance = self.torque_balance()
            mev = RY_TO_EV * 1e3
            for i, a in enumerate(self.sites):
                lines.append(f"# atom {a + 1}: one block {balance['one_block'][i] * mev:.4f} = "
                             f"sum_j J s s {balance['bonds'][i] * mev:.4f} + remainder "
                             f"{balance['remainder'][i] * mev:.4f} meV")
        lines.append("# a b  R1 R2 R3  x y z (A)  length (A)  J (meV)  folded")
        for a, b, r, v, length, j, folded in self.bond_rows:
            v = np.asarray(v) * BOHR_TO_ANGSTROM
            lines.append(f"{a + 1:3d} {b + 1:3d} {r[0]:4d} {r[1]:4d} {r[2]:4d} "
                         f"{v[0]:10.5f} {v[1]:10.5f} {v[2]:10.5f} {length * BOHR_TO_ANGSTROM:10.5f} "
                         f"{j * RY_TO_EV * 1e3:14.6f} {int(folded)}")
        with open(path, "w") as fh:
            fh.write("\n".join(lines) + "\n")


def _bond_rows(couplings, grid, divisions, sites, positions, lattice):
    """The canonical rows with the nearest image of each cell (ties shared)."""
    div = np.asarray(divisions, dtype=np.int64)
    span = [np.arange(-2, 3) * n for n in div]
    trans = np.stack(np.meshgrid(*span, indexing="ij"), axis=-1).reshape(-1, 3)
    rows = {}
    for ir, r in enumerate(grid):
        for ia, a in enumerate(sites):
            for ib, b in enumerate(sites):
                if ia == ib and not np.any(r):
                    continue
                images = r + trans
                vec = (images + positions[ib] - positions[ia]) @ lattice
                length = np.linalg.norm(vec, axis=1)
                tie = np.flatnonzero(length < length.min() + 1.0e-6)
                value = float(couplings[ir, ia, ib]) / len(tie)
                for t in tie:
                    image = tuple(int(x) for x in images[t])
                    forward = (int(a), int(b), image)
                    backward = (int(b), int(a), tuple(-x for x in image))
                    key = min(forward, backward)
                    if key in rows:
                        continue
                    if key == forward:
                        v = vec[t]
                    else:
                        v = -vec[t]
                    rows[key] = (key[0], key[1], key[2], v, float(length[t]), value, len(tie) > 1)
    return tuple(sorted(rows.values(), key=lambda row: (round(row[4], 6), row[0], row[1], row[2])))


def exchange_result(model: ExchangeSum, sites, positions, lattice, *, smearing=None,
                    **extra) -> ExchangeResult:
    """The result object of an :class:`~defuqumat.wannier.exchange.ExchangeSum`.

    ``sites`` are the atoms of the blocks, ``positions`` their crystal coordinates
    ``(ns, 3)`` (the home cell of each atom, on both routes) and ``lattice`` the
    rows ``a_i`` in bohr. ``extra`` are the acceptance numbers and the bounds.
    """
    signs = np.sign(model.moments)
    x_r = real_space(model.x, model.qgrid, model.divisions)
    j_r = np.einsum("a,b,rab->rab", signs, signs, x_r)
    imaginary = float(np.abs(j_r.imag).max())
    couplings = j_r.real.copy()
    origin = int(np.flatnonzero(~np.any(model.qgrid, axis=1))[0])
    self_term = np.diag(couplings[origin]).copy()
    couplings[origin][np.diag_indices(len(signs))] = 0.0
    div = np.asarray(model.divisions, dtype=float)
    qpoints = model.qgrid / div
    jq = np.einsum("a,b,qab->qab", signs, signs, model.x)
    jq = jq - np.einsum("a,ab->ab", self_term, np.eye(len(signs)))[None]
    positions = np.asarray(positions, dtype=float)
    lattice = np.asarray(lattice, dtype=float)
    rows = _bond_rows(couplings, model.qgrid, model.divisions, tuple(int(s) for s in sites),
                      positions, lattice)
    extra.setdefault("bounds", {})
    extra["bounds"] = dict(extra["bounds"], imaginary=MAX_IMAGINARY)
    return ExchangeResult(
        sites=tuple(int(s) for s in sites), signs=signs, moments=model.moments,
        site_energy=model.site_energy, self_term=self_term, divisions=model.divisions,
        grid=model.qgrid, qpoints=qpoints, jq_mesh=jq, couplings=couplings,
        imaginary=imaginary, positions=positions, lattice=lattice,
        fermi_energy=model.fermi_energy, degauss=model.degauss, smearing=smearing,
        nelec=model.nelec, model=model, bond_rows=rows, **extra)


# ---------------------------------------------------------------------------------------
# the plane-wave side


def spin_overlap(up, down) -> np.ndarray:
    """``S_mn(R) = <w^up_m0|S|w^dn_nR>`` in the home gauge, ``(nR, nw, nw)`` on the cells of
    the supercell of the mesh (the order of ``up.kpoints``), with ``S`` the overlap
    operator of an augmented dataset.

    Needs the states of both runs (``run_wannier(..., keep_states=True)``):
    ``S(k) = v^up(k)^+ O(k) v^dn(k)``, ``O_bb'(k) = <psi^up_bk|S|psi^dn_b'k>`` over the
    bands each set was built from. It cannot be built from ``u_matrix`` and ``amn``
    alone, since the functions do not lie in the span of the trial orbitals.
    """
    if up.states is None or down.states is None:
        raise ValueError("the overlap of the two channels needs their states: run "
                         "run_wannier with keep_states=True for both")
    _same_mesh(up, down)
    from defuqumat.wannier.exchange import mesh_grid

    nk = len(up.kpoints)
    keep_up = _kept_bands(up)
    keep_dn = _kept_bands(down)
    # every pair at the same k, so one batched call walked over k by ``map_k``
    o = np.asarray(up.states.overlaps([(k, k, None) for k in range(nk)], other=down.states))
    o = o[:, keep_up][:, :, keep_dn]
    s_k = np.einsum("kbm,kbc,kcn->kmn", up.u_matrix.conj(), o, down.u_matrix)
    s_k = home_gauge(s_k, up.kpoints, up.function_cells)
    grid = mesh_grid(up.kpoints, up.divisions)
    return real_space(s_k, grid, up.divisions)


def _direct_columns(w, e_mesh):
    """The columns of a direct solve (every solved band from the lowest) that hold the
    model's bands: the kept bands ``below`` onwards, ``below`` the kept bands under the
    model's lowest state at every mesh point; ``None`` when that count changes with k."""
    below = {int(np.sum(np.asarray(w.eigenvalues[k]) < np.min(e_mesh[k]) - 1.0e-6))
             for k in range(len(w.kpoints))}
    if len(below) != 1:
        return None
    start = below.pop()
    return _kept_bands(w)[start:start + w.num_wann]


def _kept_bands(w) -> np.ndarray:
    solved = int(w.solved_bands or w.num_bands)
    excluded = set(int(b) for b in w.excluded_bands)
    return np.array([b for b in range(solved) if b + 1 not in excluded])


def _same_mesh(up, down) -> None:
    if (tuple(up.divisions) != tuple(down.divisions)
            or not np.allclose(up.kpoints, down.kpoints, atol=1e-10)):
        raise ExchangeBasisError("the two Wannier sets are not on the same mesh")
    if not np.allclose(up.lattice, down.lattice, atol=1e-10):
        raise ExchangeBasisError("the two Wannier sets are not on the same lattice")


def require_an_exchange_regime(calculation, projections="given", engine_options=None,
                               accept_minimisation: bool = False, exclude_bands=None,
                               num_bands=None) -> None:
    """Refuse, before any state is solved, what the force theorem here does not compute.

    Every refusal here needs only the calculation and the arguments, so the facade calls
    it before the SCF; ``engine_options``, ``accept_minimisation``, ``exclude_bands`` and
    ``num_bands`` (the kept bands, ``num_wann`` when not given) are those of
    :func:`run_exchange`."""
    from defuqumat.system.symmetry import require_no_spin_flip

    system = calculation.system
    if bool(getattr(calculation, "spiral", False)) or getattr(system, "spiral_q", None) is not None:
        raise NotImplementedError(
            "the exchange of a spin spiral is not implemented: its two spinor components "
            "live on the spheres of k + q/2 and k - q/2 and run_wannier refuses it; the "
            "theorem on a spiral is the turning-frame form, not built here")
    if getattr(system, "lspinorb", False):
        raise NotImplementedError(
            "the exchange with spin-orbit coupling is not implemented: H_up - H_dn is then "
            "not an exchange field alone, and the result is a tensor with a "
            "Dzyaloshinskii-Moriya vector (the spinor form, a follow-up)")
    if getattr(system, "noncolin", False):
        raise NotImplementedError(
            "the exchange from a noncollinear reference, a spinor run included, is not "
            "implemented: one spinor Wannier set has no two channels (the spinor form)")
    if system.nspin != 2:
        raise ValueError("the exchange needs a collinear spin-polarized run (nspin = 2): "
                         f"this one has nspin = {system.nspin}, so no exchange field")
    if getattr(calculation, "magnetic_field", None) is not None or \
            getattr(system, "constrained_magnetization", "none") not in (None, "none"):
        raise NotImplementedError(
            "the exchange under a magnetic field or a constrained moment is not "
            "implemented: the constraint is a field that does not turn with a site, and "
            "its form needs the shifted denominators")
    two = getattr(system, "two_fermi_energies", False)
    if (two() if callable(two) else two) and getattr(system, "occupations", "") == "smearing":
        raise NotImplementedError(
            "the exchange of a run with two Fermi levels (a fixed tot_magnetization) is "
            "not implemented: the constraint is a uniform field that does not turn with a "
            "site; its form needs the shifted denominators")
    require_no_spin_flip(system, "the exchange")
    if getattr(getattr(calculation, "hubbard", None), "constraints", None) is not None:
        raise NotImplementedError(
            "the exchange of a ground state held by a constraint on the occupation matrix "
            "(TENSOR_MOMENTS, or an orbital constraint) is not implemented: the Hubbard "
            "potential of the state would carry the penalty's potential, which is not part "
            "of the physical Hamiltonian, and H_up - H_dn would turn it with the atom. "
            "Release the constraint (Calculator.without_orbital_constraints()) and "
            "converge first")
    options = dict(engine_options or {})
    if int(options.get("num_iter") or 0) > 0 and not accept_minimisation:
        raise ExchangeBasisError(
            f"num_iter = {options['num_iter']} minimises the spread of each channel apart: on "
            "FeO a minimised basis moved J_2 by 23 per cent and tripled the distance between "
            "the up and the down functions, and no acceptance number refuses it. Use "
            "projection only (num_iter = 0), or pass accept_minimisation=True to accept it")
    if (exclude_bands and num_bands is not None
            and str(getattr(system, "occupations", "")).startswith("tetrahedra")):
        excluded = sorted({int(b) for b in exclude_bands})
        kept = [b for b in range(1, int(num_bands) + len(excluded) + 1) if b not in excluded]
        if kept and any(kept[0] < b < kept[-1] for b in excluded):
            raise NotImplementedError(_AMONG_KEPT.format(excluded))
    if isinstance(projections, str):
        raise NotImplementedError(
            f"projections = {projections!r} is not implemented for the exchange: the "
            "functions need trial orbitals on atoms, the same in both channels; give "
            "projection lines (the recipe of the guide)")


def _occupied_mismatch(w, energies_model, level, sigma):
    """The largest distance between the model's states below ``level + 5 sigma`` and the
    run's states of the Wannier step on the mesh, Ry; refuses a count that differs."""
    cut = level + _WIDTHS_ABOVE_LEVEL * max(sigma, 0.0) + 1.0e-6
    worst = 0.0
    for k in range(len(w.kpoints)):
        model = np.sort(energies_model[k])
        mine = model[model < cut]
        if mine.size == 0:
            continue
        run = np.sort(np.asarray(w.eigenvalues[k], dtype=float))
        run = run[(run > mine[0] - 1.0e-6) & (run < cut)]
        if run.size != mine.size:
            return np.inf
        worst = max(worst, float(np.abs(run - mine).max()))
    return worst


def _offsite(h_up, h_dn, kpoints, divisions, atoms, sites):
    from defuqumat.wannier.exchange import mesh_grid

    grid = mesh_grid(kpoints, divisions)
    b = real_space(0.5 * (h_up - h_dn), grid, divisions)       # (nR, nw, nw)
    origin = int(np.flatnonzero(~np.any(grid, axis=1))[0])
    atoms = np.asarray(atoms)
    same = (atoms[:, None] == atoms[None, :]) & (atoms[:, None] >= 0)
    site_mask = np.isin(atoms, sites)
    onsite_sites = same & site_mask[:, None]
    ligand = same & ~site_mask[:, None]
    norm_sites = np.sqrt(np.sum(np.abs(b[origin][onsite_sites]) ** 2))
    lig = np.sqrt(np.sum(np.abs(b[origin][ligand]) ** 2))
    between = np.abs(b) ** 2
    between[origin][same] = 0.0
    between = np.sqrt(between.sum())
    return {"total": float(np.hypot(lig, between) / norm_sites),
            "ligands": float(lig / norm_sites), "between": float(between / norm_sites)}


def exchange_from_wannier(up, down, *, fermi_energy, degauss, smearing=None, sites=None,
                          max_band_distance=MAX_BAND_DISTANCE,
                          max_overlap_distance=MAX_OVERLAP_DISTANCE,
                          max_offsite_splitting=MAX_OFFSITE_SPLITTING,
                          max_occupied_mismatch=MAX_OCCUPIED_MISMATCH,
                          min_moment=MIN_MOMENT, direct_bands=None, kmesh=None,
                          sum_degauss=None, ligand_tol=0.1, vertex="bond",
                          min_projection_rank=MIN_PROJECTION_RANK) -> ExchangeResult:
    """The exchange from the two channels' Wannier sets (``spin = 0`` and ``spin = 1``).

    Args:
        up, down: :class:`~defuqumat.workflows.wannier.WannierFunctions` of the two
            channels on the same trial orbitals, mesh and lattice, with their states
            (``keep_states=True``), for the overlap.
        fermi_energy, degauss, smearing: the run's level (Ry), width (Ry, 0 for fixed
            occupations) and smearing name.
        sites: the atoms that turn (0-based). By default every atom with functions
            whose ``||Delta||_2`` is above ``ligand_tol`` of the largest; the others are
            ligands, whose blocks stay along ``z``.
        direct_bands: ``(points, energies)``, a fixed-density solve off the mesh
            (crystal points, ``(2, npts, nbnd)`` Ry from the lowest band), for ``eta_2``.
        kmesh: a finer mesh for the sum, through the interpolation of ``H^sigma(R)``,
            with the level found again at the model's electron count.
        vertex: what an atom turns, ``"bond"`` (default) or ``"onsite"``
            (:func:`~defuqumat.wannier.exchange.exchange_sum`).
        sum_degauss: another width (Ry) for the sum only, the level found again at the
            electron count of the run's width; for the dependence of a metal's ``J`` on
            the smearing, which leaves the Wannier model as it is.
        max_*, min_moment, min_projection_rank: the bounds (eV for the band distance,
            Ry for the occupied mismatch); a basis outside one is
            :class:`ExchangeBasisError`. The overlap and the splitting outside the sites
            are reported and bounded only when given. ``min_projection_rank`` bounds
            ``WannierFunctions.projection_rank`` of each set from below, before anything
            is summed.
    """
    from defuqumat.scf.occupations import smearing_order
    from defuqumat.wannier.exchange import mesh_grid
    from defuqumat.wannier.interpolation import band_distance, hamiltonian_at

    _same_mesh(up, down)
    up.same_functions_as(down)
    if direct_bands is None and max_band_distance is not None:
        raise ValueError(
            "eta_2 off the mesh is the bound in force, and no direct bands were given to "
            "measure it; pass direct_bands (run_exchange: band_check_points > 0), or lift the "
            "bound by name with max_band_distance=None")
    if up.spin == down.spin:
        raise ValueError("the two sets are of the same channel; pass spin = 0 and spin = 1")
    if up.spin == 1:
        up, down = down, up
    if min_projection_rank is not None:
        for name, w in (("up", up), ("down", down)):
            rank = float(getattr(w, "projection_rank", np.nan))
            if rank < min_projection_rank:
                point = int(getattr(w, "projection_rank_point", -1))
                k = np.round(np.asarray(w.kpoints)[point], 4).tolist() if point >= 0 else None
                raise ExchangeBasisError(
                    f"the projection of the trial orbitals on the kept bands of the {name} "
                    f"set lacks rank at k = {k}: s_min/s_max = {rank:.2e} against "
                    f"min_projection_rank = {min_projection_rank:.0e}. The kept bands carry an "
                    "irrep that the trial orbitals do not, or more often than they do, and "
                    "the Loewdin step takes that direction from the noise of the solve. "
                    "Change the bands (num_bands, exclude_bands, the windows) or the "
                    "projections, or lift the bound by name with min_projection_rank=None")
    if degauss and smearing is None:
        raise ValueError(f"degauss = {degauss} Ry with no smearing name: pass the run's "
                         "smearing (system.smearing), or degauss = 0 for fixed occupations")
    ngauss = smearing_order(smearing) if degauss else 0
    atoms = np.asarray(up.function_atoms)
    with_functions = sorted({int(a) for a in atoms if a >= 0})

    def raw_mesh(w, points):
        shifted, count = (None, None) if w.ws_shifts is None else w.ws_shifts
        return hamiltonian_at(points, w.rvectors, w.degeneracy, w.hoppings, shifted, count)

    hu = home_gauge(raw_mesh(up, up.kpoints), up.kpoints, up.function_cells)
    hd = home_gauge(raw_mesh(down, down.kpoints), down.kpoints, down.function_cells)
    split = (hu - hd).mean(axis=0)
    norms = {a: float(np.linalg.norm(split[np.ix_(atoms == a, atoms == a)], 2))
             for a in with_functions}
    if sites is None:
        top = max(norms.values())
        sites = [a for a in with_functions if norms[a] > ligand_tol * top]
    sites = [int(a) for a in sites]
    for a in sites:
        if a not in with_functions:
            raise ValueError(f"atom {a} has no Wannier function, so it cannot be a site")
    blocks = [np.flatnonzero(atoms == a) for a in sites]
    ligand_atoms = [a for a in with_functions if a not in sites]
    ligands = [np.flatnonzero(atoms == a) for a in ligand_atoms]
    lone = np.flatnonzero(atoms < 0)
    ligands += [np.array([m]) for m in lone]

    # The model on the mesh: its moments first, since a site needs one.
    check = exchange_sum(hu, hd, up.kpoints, up.divisions, blocks, fermi_energy, degauss,
                         ngauss, ligands=ligands, vertex=vertex)
    small = [a for a, m in zip(sites, check.moments) if abs(m) < min_moment]
    if small:
        raise ValueError(f"atoms {small} have a moment below min_moment = {min_moment} in the "
                         "model, so the sign of their moment is not defined: they cannot be sites")
    eu = np.linalg.eigvalsh(hu)
    ed = np.linalg.eigvalsh(hd)
    mismatch = max(_occupied_mismatch(up, eu, fermi_energy, degauss),
                   _occupied_mismatch(down, ed, fermi_energy, degauss))

    # The band distance off the mesh, per channel.
    eta = (np.nan, np.nan)
    points = None
    if direct_bands is not None:
        points, direct = direct_bands
        points = np.asarray(points, dtype=float)
        direct = np.asarray(direct, dtype=float)
        eta = []
        for spin, w, e_mesh in ((0, up, eu), (1, down, ed)):
            columns = _direct_columns(w, e_mesh)
            if columns is None:
                eta.append(np.inf)
                continue
            interp = w.bands(points) * RY_TO_EV
            d = direct[spin][:, columns] * RY_TO_EV
            eta.append(band_distance(d, interp, fermi_energy * RY_TO_EV, nu=2.0)[0])
        eta = tuple(float(v) for v in eta)

    # The overlap of the two sets.
    overlap = spin_overlap(up, down)
    grid = mesh_grid(up.kpoints, up.divisions)
    origin = int(np.flatnonzero(~np.any(grid, axis=1))[0])
    s0 = overlap[origin]
    distance = np.array([np.linalg.norm((s0[np.ix_(b, b)] - np.eye(len(b))) @ split[np.ix_(b, b)])
                         / np.linalg.norm(split[np.ix_(b, b)]) for b in blocks])
    functions = {"diagonal": 1.0 - np.diag(s0).real,
                 "leak": 1.0 - np.sum(np.abs(overlap) ** 2, axis=(0, 2))}
    offsite = _offsite(hu, hd, up.kpoints, up.divisions, atoms, sites)

    failed = []
    if mismatch > max_occupied_mismatch:
        failed.append(f"the occupied states of the model are not the run's on the mesh "
                      f"({mismatch:.2e} Ry against {max_occupied_mismatch:.0e}): the frozen "
                      "window does not hold them")
    if direct_bands is not None and max_band_distance is not None and max(eta) > max_band_distance:
        failed.append(f"eta_2 off the mesh {eta[0]:.4f}, {eta[1]:.4f} eV against "
                      f"{max_band_distance} eV")
    if max_overlap_distance is not None and distance.max() > max_overlap_distance:
        failed.append(f"the overlap of the up and the down functions, {distance.round(4).tolist()} "
                      f"per site, against {max_overlap_distance}")
    if max_offsite_splitting is not None and offsite["total"] > max_offsite_splitting:
        failed.append(f"the spin splitting outside the onsite blocks of the sites, "
                      f"{offsite['total']:.4f}, against {max_offsite_splitting}")
    if failed:
        raise ExchangeBasisError(
            "the Wannier basis does not hold the assumptions of the force theorem: "
            + "; ".join(failed) + ". Raise a bound by its keyword to accept the basis; the "
            "result then records the bounds in force")

    if kmesh is None and sum_degauss is None:
        model = check
    else:
        from defuqumat.workflows.wannier import uniform_mesh

        kmesh = tuple(up.divisions) if kmesh is None else tuple(int(n) for n in kmesh)
        width = degauss if sum_degauss is None else float(sum_degauss)
        fine = uniform_mesh(kmesh)
        hu_f = home_gauge(raw_mesh(up, fine), fine, up.function_cells)
        hd_f = home_gauge(raw_mesh(down, fine), fine, down.function_cells)
        count = float((occupations(eu, fermi_energy, degauss, ngauss).sum()
                       + occupations(ed, fermi_energy, degauss, ngauss).sum()) / len(eu))
        level = fermi_level_for_count(np.stack([np.linalg.eigvalsh(hu_f),
                                                np.linalg.eigvalsh(hd_f)]),
                                      count, width, ngauss)
        model = exchange_sum(hu_f, hd_f, fine, kmesh, blocks, level, width, ngauss,
                             ligands=ligands, vertex=vertex)

    if np.any(np.sign(model.moments) != np.sign(check.moments)):
        raise ValueError("the sign of a moment differs between the mesh of the run and the "
                         "interpolated mesh")
    closure = model.closure / (-model.site_energy[:, None])
    lig = {}
    reference = check
    for i, a in enumerate(ligand_atoms):
        lig[a] = {"delta_norm": norms[a],
                  "moment": float(block_moments(reference, [ligands[i]])[0])}
    crystal = _atom_positions(up)
    result = exchange_result(
        model, sites, crystal[sites], up.lattice, smearing=smearing,
        band_distance=eta, occupied_mismatch=mismatch, overlap_distance=distance,
        overlap_functions=functions, offsite_splitting=offsite, closure=closure,
        ligands=lig, band_check_points=points,
        bounds={"band_distance": max_band_distance, "overlap_distance": max_overlap_distance,
                "offsite_splitting": max_offsite_splitting,
                "occupied_mismatch": max_occupied_mismatch, "min_moment": min_moment,
                "projection_rank": min_projection_rank})
    _warn_ligand_share(result)
    scale = max(float(np.abs(result.couplings).max()), 1.0e-300)
    if result.imaginary > MAX_IMAGINARY * scale:
        raise ExchangeBasisError(
            f"max |Im J(R)| is {result.imaginary:.2e} Ry against max |J| {scale:.2e}: the "
            "model carries an antisymmetric coupling, which a collinear run without "
            "spin-orbit coupling cannot; the two sets are not one spinor model")
    return result


def _warn_ligand_share(result) -> None:
    """Warn when the elements between a site and a ligand carry a part of the torque that is
    not small against ``sum_j J s s``: there ``J`` depends on how they turn."""
    share = result.model.ligand_share if result.model is not None else None
    if share is None or not np.any(share):
        return
    bonds = result.torque_balance()["bonds"]
    ratio = np.abs(share) / np.maximum(np.abs(bonds), 1.0e-300)
    if ratio.max() < 0.1:
        return
    import warnings

    mev = RY_TO_EV * 1.0e3
    warnings.warn(
        f"the ligand share of the torque, the elements of H_up - H_dn between a site and a "
        f"ligand, is {np.round(share * mev, 1).tolist()} meV per site against "
        f"sum_j J s s = {np.round(bonds * mev, 1).tolist()} meV, so J depends on how they "
        f"turn, which the vertex fixes (vertex = {result.vertex!r}; compare "
        "vertex='onsite' and vertex='bond')", stacklevel=3)


def _atom_positions(w) -> np.ndarray:
    """Crystal positions of the atoms with functions, from the trial sites and their cells."""
    nat = len(w.atom_symbols)
    out = np.full((nat, 3), np.nan)
    for m, a in enumerate(w.function_atoms):
        if a >= 0:
            out[a] = np.asarray(w.trial[m].site_frac, dtype=float) - np.asarray(w.function_cells[m])
    return out


def run_exchange(system, pseudos, density, *, num_wann, projections, fermi_energy,
                 sites=None, divisions=None, num_bands=None, dis_win=None, dis_froz=None,
                 exclude_bands=None, symmetry=None, engine_options=None,
                 band_check_points: int = 12, kmesh=None, becsum: tuple = (), ns=None,
                 tau=None, conv_thr: float = 1.0e-10, k_batch="default", calculation=None,
                 max_band_distance=MAX_BAND_DISTANCE, max_overlap_distance=MAX_OVERLAP_DISTANCE,
                 max_offsite_splitting=MAX_OFFSITE_SPLITTING,
                 max_occupied_mismatch=MAX_OCCUPIED_MISMATCH,
                 min_moment=MIN_MOMENT, seed: int = 7, vertex: str = "bond",
                 accept_minimisation: bool = False,
                 min_projection_rank=MIN_PROJECTION_RANK) -> ExchangeResult:
    """The exchange of a converged ``nspin = 2`` run by the force theorem.

    Two :func:`~defuqumat.workflows.wannier.run_wannier` calls (``spin = 0``, ``1``) with
    the same projections, windows (eV) and options, ``keep_states=True``, and the engine
    options defaulting to projection only (``num_iter = 0``, ``dis_num_iter = 0``: a
    minimisation turns the two channels apart); then a fixed-density solve at
    ``band_check_points`` random points (``seed``) for ``eta_2``; then
    :func:`exchange_from_wannier`. ``fermi_energy`` is the run's level in Ry; for fixed
    occupations (``degauss = 0``) it is taken at the middle of the gap of the model.

    ``vertex`` is what an atom turns (``"bond"``, the default, or ``"onsite"``).
    ``num_iter > 0`` is refused unless ``accept_minimisation=True``: on FeO a minimised
    basis (no site group, 200 steps) moved ``J_2`` by 23 per cent under the onsite vertex,
    and no acceptance number in force sees it. ``dis_num_iter > 0`` was not measured and is
    not refused.
    """
    from defuqumat.scf.driver import Calculation
    from defuqumat.system.kpoints import KPoints
    from defuqumat.workflows.nscf import fixed_density_bands
    from defuqumat.system.symmetry import require_no_spin_flip
    from defuqumat.workflows.wannier import run_wannier

    # the group first, before a Calculation is built (test_spin_flip_symmetry's rule)
    require_no_spin_flip(system, "the exchange")
    if calculation is None:
        calculation = Calculation(system, pseudos)
    degauss = float(getattr(system, "degauss", 0.0) or 0.0)
    if getattr(system, "occupations", "smearing") != "smearing":
        degauss = 0.0
    require_an_exchange_regime(calculation, projections, engine_options, accept_minimisation,
                               exclude_bands, num_wann if num_bands is None else num_bands)
    options = dict(engine_options or {})
    options.setdefault("num_iter", 0)
    options.setdefault("dis_num_iter", 0)
    sets = []
    for spin in (0, 1):
        sets.append(run_wannier(
            system, pseudos, density, num_wann=num_wann, projections=projections,
            divisions=divisions, num_bands=num_bands, spin=spin, dis_win=dis_win,
            dis_froz=dis_froz, exclude_bands=exclude_bands, symmetry=symmetry,
            engine_options=options, becsum=becsum, ns=ns, tau=tau, conv_thr=conv_thr,
            k_batch=k_batch, calculation=calculation, keep_states=True))
    up, down = sets
    if not degauss:
        fermi_energy = _gap_middle(calculation, up, down)
    direct = None
    if band_check_points:
        rng = np.random.default_rng(seed)
        points = rng.random((int(band_check_points), 3))
        kpoints = KPoints.from_crystal(points, np.full(len(points), 1.0 / len(points)),
                                       system.cell, precision=system.kpoints.precision)
        nbnd = int(up.solved_bands or up.num_bands) + 4
        # ``calculation`` is not forwarded: fixed_density_states refuses one beside a
        # caller-built k-set, so the band check builds its own at these points
        _, _, energies = fixed_density_bands(system, pseudos, density, kpoints=kpoints,
                                             nbnd=nbnd, conv_thr=conv_thr, ns=ns, tau=tau,
                                             becsum=becsum, k_batch=k_batch)
        direct = (points, np.asarray(energies, dtype=float))
    smearing = getattr(system, "smearing", None) if degauss else None
    try:
        return exchange_from_wannier(
            up, down, fermi_energy=fermi_energy, degauss=degauss, smearing=smearing,
            sites=sites, max_band_distance=max_band_distance,
            max_overlap_distance=max_overlap_distance,
            max_offsite_splitting=max_offsite_splitting,
            max_occupied_mismatch=max_occupied_mismatch, min_moment=min_moment,
            direct_bands=direct, kmesh=kmesh, vertex=vertex,
            min_projection_rank=min_projection_rank)
    finally:
        del up, down, sets


def _gap_middle(calculation, up, down) -> float:
    """The level of a run without a smearing, at the middle of the gap of the two channels'
    states of the Wannier step; refused when no single level gives the run's occupations.

    Fixed occupations fill the lowest ``n_sigma`` solved bands of each channel at every
    k-point, ``(n_up, n_dn) = spin_electron_counts(nelec, tot_magnetization)``, so the
    filling of every kept and excluded band is known: the level is the middle between the
    highest occupied and the lowest empty kept state over the mesh and both channels, and
    is refused when the first is not below the second (the constrained moment, whose form
    needs the shifted denominators) or a count is not whole. Tetrahedra have no count per
    channel: the level is taken at the pooled count, with the excluded bands below the set
    full in both channels, and refused when the number of states under it changes with k
    in either channel (a metal) or when an excluded band lies among the kept ones."""
    system = calculation.system
    nelec = float(calculation.nelec)
    nk = len(up.kpoints)
    if str(getattr(system, "occupations", "fixed")).startswith("tetrahedra"):
        kept = _kept_bands(up)
        excluded = [int(b) - 1 for b in up.excluded_bands]
        if any(kept[0] < b < kept[-1] for b in excluded):
            raise NotImplementedError(_AMONG_KEPT.format([b + 1 for b in excluded]))
        count = nelec * nk - 2 * sum(1 for b in excluded if b < kept[0]) * nk
        flat = np.sort(np.concatenate([np.asarray(up.eigenvalues).ravel(),
                                       np.asarray(down.eigenvalues).ravel()]))
        n = int(round(count))
        if abs(n - count) > 1.0e-6 or n <= 0 or n >= flat.size or flat[n] - flat[n - 1] < 1.0e-8:
            raise NotImplementedError(
                "tetrahedra, taken here as a step, with no gap at the electron count: no "
                "single level separates the occupied from the empty states; use a smearing")
        level = 0.5 * (flat[n - 1] + flat[n])
        for w in (up, down):
            under = np.sum(np.asarray(w.eigenvalues) < level, axis=1)
            if np.unique(under).size != 1:
                raise NotImplementedError(
                    "tetrahedra, taken here as a step, on a metal: the number of states of a "
                    f"channel under the level {level:.6f} Ry changes with k "
                    f"({sorted(set(int(u) for u in under))}); use a smearing")
        return float(level)
    from defuqumat.scf.occupations import spin_electron_counts

    counts = spin_electron_counts(nelec, getattr(system, "tot_magnetization", None))
    highest, lowest = -np.inf, np.inf
    for w, n_sigma in zip((up, down), counts):
        if abs(n_sigma - round(n_sigma)) > 1.0e-8:
            raise NotImplementedError(
                f"fixed occupations with a channel count of {n_sigma} electrons, which is not "
                "whole: the run's occupations are not a step in that channel")
        occupied = _kept_bands(w) < int(round(n_sigma))
        e = np.asarray(w.eigenvalues, dtype=float)
        if occupied.any():
            highest = max(highest, float(e[:, occupied].max()))
        if (~occupied).any():
            lowest = min(lowest, float(e[:, ~occupied].min()))
    if not (np.isfinite(highest) and np.isfinite(lowest)) or lowest - highest < 1.0e-8:
        raise NotImplementedError(
            f"fixed occupations with {counts[0]:g} up and {counts[1]:g} down electrons whose "
            f"highest occupied kept state ({highest:.6f} Ry) is not below the lowest empty "
            f"one ({lowest:.6f} Ry): no single level holds the run's occupations. That is "
            "the constrained moment, whose form needs the shifted denominators")
    return 0.5 * (highest + lowest)


_AMONG_KEPT = ("an excluded band among the kept ones ({}) under tetrahedra: its filling is not "
               "known to the level search; exclude bands below or above the set only, or "
               "use a smearing")
