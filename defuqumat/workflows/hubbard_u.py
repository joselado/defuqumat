"""The Hubbard U of this code's own projectors, by linear response.

Cococcioni and de Gironcoli, Phys. Rev. B **71**, 035105 (2005), arXiv
cond-mat/0405160, Eqs. (18)-(19) and the "further considerations" after them.
A value of ``U`` belongs to the projectors it is measured with, so a ``U`` from
another code or another projector set is another functional; this measures the
one that belongs to the ``HUBBARD`` card of the run.

**The method.** A shift ``alpha`` of the potential on the shell of one site
``I``, the ``ALPHA`` of the ``HUBBARD`` card, is the term ``alpha Tr n_I`` in the
energy (:mod:`defuqumat.hubbard.energy`, whose potential is ``jax.grad`` of it).
Starting from the self-consistent potential of the ground state, the change of
the occupation ``N_J = Tr n_J`` (both spin channels) of every site ``J`` of a
supercell is measured twice:

* at the **first iteration**, with the Hartree and exchange-correlation
  potential frozen at the ground state's, which is the bare response
  ``chi0_IJ = dN_J / dalpha_I``;
* at **self-consistency**, which is the screened response ``chi_IJ``.

Then ``U_I = (chi0^-1 - chi^-1)_II``, Eq. (19), with the two matrices over the
sites of the supercell.

**What is done, step by step.**

1. The supercell is the primitive cell repeated ``(n1, n2, n3)`` times. Each
   Hubbard atom of the primitive cell is perturbed once, in the first image, and
   that atom is given a species of its own (``Fe1`` becomes ``Fe3``, the same
   dataset) so that no operation of the run maps it onto another atom; the
   ground state is computed on the same split, so the perturbed runs and the
   ground state share their group and their k-points. Every shell the card names
   carries ``U = 1e-8`` eV and nothing else (:data:`MARKER_U`): the response is
   measured on the ground state **without** ``U``, as in the paper, and the
   marker is what makes ``pw.x`` count the shell. Any ``U`` on the input card is
   replaced by the marker; only its shells and its projector type are kept.
2. Each perturbed run starts from the ground state (``starting_from``: density,
   ``becsum``, ``ns`` and wavefunctions), always in the mixing loop with
   ``mixing_fixed_ns = 0`` whatever the input asks (a reset of ``ns`` or a solver
   that converges first would take away the first iteration; the ground state keeps
   the input's choice), and :func:`require_a_first_iteration` checks that it was
   recorded. It runs with ``diago_thr_init`` tight, so its
   first diagonalisation is at the ground state's potential plus ``alpha P_I``.
   ``history[0]['hubbard_traces']`` is the occupation matrix of that
   diagonalisation before any mixing, which is what ``pw.x`` prints at its first
   iteration; the converged ``ns`` gives the screened response. The Fermi level
   is found again in both, so the electron count is kept.
3. ``dN_J/dalpha`` is a least-squares slope of ``N_J`` against ``alpha``: the
   screened one of a straight line over the ground state (``alpha = 0``) and the
   given ``alphas``, the bare one at zero shift of a cubic over the ``alphas``
   alone (with four shifts or more; a line with fewer), because the first
   iteration of a metal is not linear at 0.1 eV and a line keeps the third order
   (FeO: -1.1307 per eV from a line, -1.1527 from the cubic, -1.1521 from a line
   at 0.01 and 0.02 eV). The bare fit leaves the ground state out, since the first iteration at zero
   shift is the ground state's output, offset from it by its residual times
   ``chi0`` (:attr:`HubbardResponse.bare_offset`). The screened residual is the
   check of the screened line, and the odd secants ``D(a)`` of the bare points
   (:attr:`HubbardResponse.bare_secants`) show the nonlinearity the cubic takes
   out.
4. The supercell matrices are filled by translation: perturbing primitive atom
   ``p`` in the first image gives the row of every site ``(p, R)``, since
   ``chi_{(p,R),(q,R')} = chi_{(p,0),(q,R'-R)}`` on the periodic ground state.
   They are made symmetric (``(chi + chi^T)/2``); the largest asymmetry is kept.
5. ``background='neutral'`` (the default) is the paper's charge neutrality: one
   more row and column, the "delocalized background", whose elements make every
   row and every column sum to zero. Both matrices then have the uniform vector
   as a null vector, and ``chi0^-1 - chi^-1`` is taken as QE's ``hp.x`` takes it
   (``HP/src/hp_postproc.f90``, ``background_correction``): a constant ``c`` is
   added to every element of both, the two are inverted, and the difference does
   not depend on ``c`` (exactly: ``(A + c 11^T)^-1 = A^+ + 11^T / (c m^2)`` for a
   symmetric ``A`` with ``A 1 = 0`` and ``m`` the size). ``background='no'``
   inverts the plain matrices, which is ``hp.x``'s default.

**Not here**: the Sternheimer route of ``HP/`` (density-functional perturbation
theory on a mesh of ``q``), the extrapolation of the paper to larger supercells,
the self-consistent ``U`` measured on a ground state that has one (``pw.x`` then
holds the Hubbard potential fixed, ``hub_pot_fix``; refused at the card), the
intersite ``V``, a spinor run and a non-diagonal supercell. Symmetry is not used
to save perturbed runs: each Hubbard atom of the primitive cell is perturbed.
"""

from __future__ import annotations

import itertools
import json
import re
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from defuqumat.io.pwin import Card, PwInput, format_pw_input, parse_pw_input
from defuqumat.system.elements import element_symbol
from defuqumat.units import RY_TO_EV

__all__ = [
    "DEFAULT_ALPHAS",
    "MARKER_U",
    "HubbardResponse",
    "ResponsePlan",
    "hubbard_matrix",
    "hubbard_u_response",
    "plan_response",
    "read_pw_outputs",
    "require_a_first_iteration",
    "require_alone_in_its_orbit",
    "write_pw_inputs",
]

#: The potential shifts, in eV: large enough for the five decimals that ``pw.x``
#: prints its traces with and for a small scatter of the screened slope at
#: ``conv_thr = 1e-10``. The bare response of a metal is not linear at 0.1 eV,
#: which the cubic bare fit takes out (``PLAN.md`` P219).
DEFAULT_ALPHAS = (-0.1, -0.05, 0.05, 0.1)

#: The ``U``, in eV, on every measured shell: the marker of the recipe, which
#: makes ``pw.x`` count the shell and changes no number of the response.
MARKER_U = 1.0e-8

#: The constant ``hp.x`` adds before inverting the singular neutral matrices.
#: The difference of the two inverses does not depend on it.
NEUTRAL_SHIFT = 0.01

#: ``&system`` variables carried into the supercell unchanged.
_SYSTEM_COPIED = frozenset({
    "ecutwfc", "ecutrho", "occupations", "smearing", "degauss", "nspin",
    "input_dft", "nosym", "noinv", "ecfixed", "qcutz", "q2sigma",
})
#: ``&system`` variables that count something per cell, scaled by its number.
_SYSTEM_SCALED = frozenset({"nbnd", "tot_magnetization", "tot_charge"})
#: ``&system`` variables the supercell rewrites.
_SYSTEM_REWRITTEN = frozenset({
    "ibrav", "celldm", "a", "b", "c", "cosab", "cosac", "cosbc", "nat", "ntyp",
})
#: Per-species ``&system`` variables, and the position of the species index.
_SYSTEM_PER_SPECIES = {"starting_magnetization": 0, "hubbard_occ": 0,
                       "starting_ns_eigenvalue": 2}
#: The cards the supercell knows how to write.
_CARDS = frozenset({"ATOMIC_SPECIES", "ATOMIC_POSITIONS", "CELL_PARAMETERS",
                    "K_POINTS", "HUBBARD", "STARTING_MOMENTS"})
#: Added to ``&electrons`` of a perturbed ``pw.x`` run: restart from the ground state.
_PW_RESTART = {"startingpot": "file", "startingwfc": "file"}
#: The ``run_scf`` options that build the ``Calculation`` rather than drive the loop.
_SETUP = ("diagonalization", "k_batch", "david", "projectors", "memory_mode",
          "band_batch", "band_precision")


def _refuse(what: str) -> NotImplementedError:
    return NotImplementedError(
        f"the linear-response U builds a supercell from the input, and {what}")


@dataclass(frozen=True)
class ResponsePlan:
    """The supercell inputs of one linear-response measurement.

    ``ground`` is the ``pw.x`` input of the ground state with the perturbed atoms
    split into species of their own; :meth:`perturbed` adds the ``ALPHA`` line of
    one of them. ``sites`` are the supercell atoms (from 0) with a Hubbard shell,
    ``site_atom`` the primitive atom of each and ``site_cell`` its image
    ``(i, j, k)``. ``perturbed_atoms`` maps a primitive Hubbard atom to its
    supercell atom, the label it was given and the shell (``'3d'``).
    """

    supercell: tuple[int, int, int]
    ground: str
    species_parent: tuple[int, ...]
    sites: tuple[int, ...]
    site_atom: tuple[int, ...]
    site_cell: tuple[tuple[int, int, int], ...]
    perturbed_atoms: dict
    nspin: int

    def perturbed(self, atom: int, alpha: float, *, pw: bool = False,
                  diago_thr_init: float = 1.0e-10) -> str:
        """The input with ``ALPHA`` (eV) on primitive atom ``atom``.

        ``pw=True`` adds ``startingpot = startingwfc = 'file'`` and
        ``diago_thr_init``, the restart ``pw.x`` needs (it refuses ``ALPHA``
        otherwise, ``potinit.f90``); this code restarts through ``starting_from``.
        """
        _, label, shell = self.perturbed_atoms[atom]
        pwin = parse_pw_input(self.ground)
        card = pwin.card("HUBBARD")
        lines = card.lines + (f"ALPHA {label}-{shell} {float(alpha)!r}",)
        cards = dict(pwin.cards)
        cards["HUBBARD"] = Card("HUBBARD", card.option, lines)
        namelists = {name: dict(values) for name, values in pwin.namelists.items()}
        if pw:
            electrons = namelists.setdefault("electrons", {})
            electrons.update(_PW_RESTART)
            electrons["diago_thr_init"] = float(diago_thr_init)
        return format_pw_input(PwInput(namelists=namelists, cards=cards))

    def to_json(self) -> dict:
        return {"supercell": list(self.supercell), "ground": self.ground,
                "species_parent": list(self.species_parent), "sites": list(self.sites),
                "site_atom": list(self.site_atom),
                "site_cell": [list(c) for c in self.site_cell],
                "perturbed_atoms": {str(k): list(v) for k, v in self.perturbed_atoms.items()},
                "nspin": self.nspin}

    @classmethod
    def from_json(cls, data: dict) -> "ResponsePlan":
        return cls(
            supercell=tuple(data["supercell"]), ground=data["ground"],
            species_parent=tuple(data["species_parent"]), sites=tuple(data["sites"]),
            site_atom=tuple(data["site_atom"]),
            site_cell=tuple(tuple(c) for c in data["site_cell"]),
            perturbed_atoms={int(k): tuple(v) for k, v in data["perturbed_atoms"].items()},
            nspin=int(data["nspin"]))


def _indexed(value) -> dict:
    """An indexed variable as a dict, a bare value being index 1."""
    if isinstance(value, dict):
        return dict(value)
    return {(1,): value}


def _hubbard_shells(card: Card | None) -> tuple[str, dict]:
    """``(projectors, {label: shell})`` from the ``HUBBARD`` card, which may hold only ``U``."""
    if card is None:
        raise ValueError(
            "the linear-response U needs a HUBBARD card naming the shells to measure "
            "(any U, e.g. 'U Fe-3d 1e-8'); it has none")
    shells = {}
    for line in card.lines:
        fields = line.split()
        if not fields:
            continue
        if fields[0].upper() != "U" or len(fields) != 3:
            raise _refuse(
                f"its HUBBARD card has {line!r}: only 'U label-shell value' lines are "
                "read, since the response is measured on the ground state without U and "
                "the card only names the shells (J0, BETA, ALPHA, the full functional, "
                "the intersite V and orbital indices are not carried)")
        label, _, shell = fields[1].partition("-")
        shells[label] = shell
    return (card.option or "atomic"), shells


def _new_label(element: str, taken: set) -> str:
    """A species label of at most three characters, ``Fe3``, not already used."""
    for suffix in [str(i) for i in range(1, 10)] + list("abcdefghijklmnopqrstuvwxyz"):
        label = element + suffix
        if len(label) <= 3 and label.lower() not in taken:
            return label
    raise ValueError(f"no free species label for {element}")


def plan_response(pwin: PwInput, supercell=(1, 1, 1), *, marker: float = MARKER_U) -> ResponsePlan:
    """The supercell inputs of the measurement, from the primitive input ``pwin``.

    A diagonal ``supercell`` of the primitive cell; the k-mesh is divided by it,
    so the sampling of the Brillouin zone is the primitive run's and the size
    dependence is not a k-point convergence.
    """
    from defuqumat.system.builder import build_system

    n = tuple(int(x) for x in supercell)
    if len(n) != 3 or min(n) < 1:
        raise ValueError(f"supercell {supercell!r}: three positive integers, a diagonal repetition")
    ncell = n[0] * n[1] * n[2]
    calculation = str(pwin.get("control", "calculation", "scf")).strip().lower()
    if calculation != "scf":
        raise _refuse(f"calculation = {calculation!r} is not 'scf'")
    for name in pwin.cards:
        if name not in _CARDS:
            raise _refuse(f"the card {name} is not one it knows how to repeat")
    system_in = pwin.namelists.get("system", {})
    for key in system_in:
        if key not in (_SYSTEM_COPIED | _SYSTEM_SCALED | _SYSTEM_REWRITTEN
                       | set(_SYSTEM_PER_SPECIES)):
            raise _refuse(f"&system has {key}, which it does not know how to carry")
    nspin = int(system_in.get("nspin", 1))
    if nspin not in (1, 2):
        raise _refuse(f"nspin = {nspin}: a spinor run is not measured")

    projectors, shells = _hubbard_shells(pwin.card("HUBBARD"))
    primitive = build_system(pwin)
    species = [s.name for s in primitive.structure.species]
    missing = [label for label in shells if label not in species]
    if missing:
        raise ValueError(f"HUBBARD names {missing}, which are not species of the input")
    at = np.asarray(primitive.cell.at, dtype=float)
    tau = np.asarray(primitive.structure.positions, dtype=float)
    types = list(primitive.structure.types)
    nat = len(types)
    hubbard_atoms = [a for a in range(nat) if species[types[a]] in shells]

    kcard = pwin.card("K_POINTS")
    if kcard is None or (kcard.option or "").lower() != "automatic":
        raise _refuse("needs K_POINTS automatic, so that the mesh can be divided by the supercell")
    values = [int(x) for x in kcard.lines[0].split()]
    mesh, shift = values[:3], values[3:6]
    if n != (1, 1, 1) and (any(shift) or any(m % k for m, k in zip(mesh, n))):
        raise _refuse(
            f"the mesh {tuple(mesh)} shifted by {tuple(shift)} does not fold onto the "
            f"supercell {n}: give an unshifted mesh divisible by it, so that both cells "
            "sample the zone alike")

    cells = list(itertools.product(range(n[0]), range(n[1]), range(n[2])))
    # supercell atom index = cell * nat + primitive atom
    labels = []
    for c in cells:
        labels.extend(species[t] for t in types)
    counts = {label: labels.count(label) for label in set(labels)}
    taken = {s.lower() for s in species}
    species_out = list(species)
    parent = list(range(len(species)))
    perturbed = {}
    for a in hubbard_atoms:
        label = species[types[a]]
        if counts[label] > 1:
            new = _new_label(element_symbol(label), taken)
            taken.add(new.lower())
            species_out.append(new)
            parent.append(types[a])
            labels[a] = new
            counts[label] -= 1
        else:
            new = label
        perturbed[a] = (a, new, shells[label])

    # &system
    system = {}
    for key, value in system_in.items():
        if key in _SYSTEM_COPIED:
            system[key] = value
        elif key in _SYSTEM_SCALED:
            system[key] = value * ncell
        elif key in _SYSTEM_PER_SPECIES:
            position = _SYSTEM_PER_SPECIES[key]
            entries = _indexed(value)
            for index, item in list(entries.items()):
                kind = index[position] - 1
                for new_kind, p in enumerate(parent):
                    if new_kind >= len(species) and p == kind:
                        new_index = list(index)
                        new_index[position] = new_kind + 1
                        entries[tuple(new_index)] = item
            system[key] = entries
    system.update({"ibrav": 0, "nat": nat * ncell, "ntyp": len(species_out)})
    namelists = {name: dict(values) for name, values in pwin.namelists.items()}
    namelists["system"] = system

    super_at = at * np.asarray(n, dtype=float)[:, None]
    positions = []
    for c in cells:
        shift_r = np.asarray(c, dtype=float) @ at
        positions.extend(tau + shift_r)
    species_card = pwin.require_card("ATOMIC_SPECIES")
    by_label = {line.split()[0]: line.split()[1:] for line in species_card.lines}
    species_lines = tuple(
        f"{label} {' '.join(by_label[species[parent[k]]])}"
        for k, label in enumerate(species_out))
    hubbard_lines = tuple(
        f"U {label}-{shells[species[parent[k]]]} {marker!r}"
        for k, label in enumerate(species_out) if species[parent[k]] in shells)
    cards = {
        "CELL_PARAMETERS": Card("CELL_PARAMETERS", "bohr",
                                tuple(" ".join(repr(float(x)) for x in row) for row in super_at)),
        "ATOMIC_SPECIES": Card("ATOMIC_SPECIES", None, species_lines),
        "ATOMIC_POSITIONS": Card("ATOMIC_POSITIONS", "bohr", tuple(
            f"{label} " + " ".join(repr(float(x)) for x in r)
            for label, r in zip(labels, positions))),
        "K_POINTS": Card("K_POINTS", "automatic",
                         (" ".join(str(m // k) for m, k in zip(mesh, n)) + " "
                          + " ".join(str(x) for x in (shift or [0, 0, 0])),)),
        "HUBBARD": Card("HUBBARD", projectors, hubbard_lines),
    }
    moments = pwin.card("STARTING_MOMENTS")
    if moments is not None:
        cards["STARTING_MOMENTS"] = Card("STARTING_MOMENTS", moments.option,
                                         tuple(moments.lines) * ncell)
    ground = format_pw_input(PwInput(namelists=namelists, cards=cards))

    sites, site_atom, site_cell = [], [], []
    for ci, c in enumerate(cells):
        for a in hubbard_atoms:
            sites.append(ci * nat + a)
            site_atom.append(a)
            site_cell.append(c)
    return ResponsePlan(
        supercell=n, ground=ground, species_parent=tuple(parent), sites=tuple(sites),
        site_atom=tuple(site_atom), site_cell=tuple(site_cell),
        perturbed_atoms=perturbed, nspin=nspin)


def hubbard_matrix(chi0: np.ndarray, chi: np.ndarray, background: str = "neutral",
                   shift: float = NEUTRAL_SHIFT) -> np.ndarray:
    """``chi0^-1 - chi^-1``, with the paper's neutral background or without it.

    ``'neutral'`` is ``background_correction`` of ``HP/src/hp_postproc.f90``:
    the matrix grows a last row and column holding minus each row sum, the corner
    holding the sum of all, so that every row and column sums to zero; ``shift``
    is added to every element of both before the inversion, and the difference
    does not depend on it. The returned matrix includes the background row and
    column; its first ``nsites`` diagonal elements are the ``U`` of the sites.
    """
    def extended(m):
        m = np.asarray(m, dtype=float)
        if background == "no":
            return m
        if background != "neutral":
            raise ValueError(f"background = {background!r}: 'neutral' or 'no'")
        size = m.shape[0]
        out = np.zeros((size + 1, size + 1))
        out[:size, :size] = m
        out[:size, size] = -m.sum(axis=1)
        out[size, :size] = out[:size, size]
        out[size, size] = -out[:size, size].sum()
        return out + shift

    return np.linalg.inv(extended(chi0)) - np.linalg.inv(extended(chi))


@dataclass(frozen=True)
class HubbardResponse:
    """The measured responses and the ``U`` that follows from them.

    Occupations ``N = Tr n`` of both spin channels, per site of the supercell in
    the order of :attr:`ResponsePlan.sites`; ``alphas`` in eV, so the responses
    are in 1/eV and ``U`` in eV.

    ``bare[p, k, j]`` and ``screened[p, k, j]`` are site ``j``'s occupation at
    the first iteration and at self-consistency with ``alphas[k]`` on primitive
    atom ``perturbed[p]``; ``ground[j]`` is the ground state's.
    """

    plan: ResponsePlan
    alphas: np.ndarray
    perturbed: tuple[int, ...]
    ground: np.ndarray
    bare: np.ndarray
    screened: np.ndarray
    background: str = "neutral"
    #: Iterations of each perturbed run, ``(nperturbed, nalpha)``.
    iterations: np.ndarray | None = None
    energies: np.ndarray | None = None
    ground_energy: float | None = None
    extra: dict = field(default_factory=dict)

    # -- slopes ----------------------------------------------------------
    def _fit(self, occupations, with_ground: bool, cubic: bool = False):
        """Slopes, largest residuals and intercepts of ``N_j`` against ``alpha``.

        The screened line is straight and takes the ground state as its point at
        ``alpha = 0``, since that is the converged run at zero shift. The bare
        line does not take it: the first iteration from a ground state converged
        to ``conv_thr`` is that state's output, which differs from it by the
        state's own residual amplified by ``chi0`` (a constant offset in every
        bare point, +-2e-4 electrons between the two codes on FeO at
        ``conv_thr = 1e-10``, ``PLAN.md`` P219). It cancels in the slope.

        ``cubic`` adds ``alpha^2`` and ``alpha^3`` to the line, which the bare
        fit takes when there are four shifts or more: the first iteration of a
        metal is not linear at 0.1 eV (FeO's odd secants are -1.14626 at 0.05 eV
        and -1.12684 at 0.1 eV), and a straight line over symmetric shifts keeps
        that third order in its slope. With the shifts ``+-a`` and ``+-2a`` the
        slope is ``(4 D(a) - D(2a)) / 3``, ``D(a) = (N(a) - N(-a)) / 2a``.
        """
        x = np.concatenate([[0.0], self.alphas]) if with_ground else self.alphas
        powers = (0, 1, 2, 3) if cubic else (0, 1)
        design = np.vstack([x ** k for k in powers]).T
        slopes = np.zeros(occupations.shape[::2])
        intercepts = np.zeros(occupations.shape[::2])
        residual = np.zeros(occupations.shape[0])
        for p in range(occupations.shape[0]):
            y = (np.vstack([self.ground[None, :], occupations[p]]) if with_ground
                 else occupations[p])
            coef, *_ = np.linalg.lstsq(design, y, rcond=None)
            intercepts[p], slopes[p] = coef[0], coef[1]
            residual[p] = np.max(np.abs(design @ coef - y))
        return slopes, residual, intercepts

    @property
    def bare_fit(self) -> str:
        """``'cubic'`` with four shifts or more, ``'line'`` with fewer."""
        return "cubic" if np.unique(self.alphas).size >= 4 else "line"

    @property
    def bare_slopes(self) -> np.ndarray:
        """``dN_j/dalpha`` at the first iteration, ``(nperturbed, nsites)``, 1/eV.

        The slope at zero shift of a cubic in ``alpha`` (:attr:`bare_fit`), so
        the third order of the first iteration is not in it.
        """
        return self._fit(self.bare, False, self.bare_fit == "cubic")[0]

    @property
    def screened_slopes(self) -> np.ndarray:
        """``dN_j/dalpha`` at self-consistency, ``(nperturbed, nsites)``, 1/eV."""
        return self._fit(self.screened, with_ground=True)[0]

    @property
    def bare_secants(self) -> dict:
        """``{a: D(a)}`` for every pair of shifts ``+-a``, ``D = (N(a) - N(-a)) / 2a``.

        Each ``(nperturbed, nsites)``, 1/eV. The constant offset of the bare
        points cancels in a secant, and their spread over ``a`` is the odd
        nonlinearity that the cubic fit removes: the linearity check of the bare
        response, where the residual of a line is not one.
        """
        out = {}
        for k, a in enumerate(self.alphas):
            if a > 0 and np.any(np.isclose(self.alphas, -a)):
                m = int(np.flatnonzero(np.isclose(self.alphas, -a))[0])
                out[float(a)] = (self.bare[:, k] - self.bare[:, m]) / (2.0 * a)
        return dict(sorted(out.items()))

    @property
    def residuals(self) -> dict:
        """The largest distance of a point from its fitted curve, per perturbed atom.

        ``{'bare': (nperturbed,), 'screened': (nperturbed,)}``, in electrons. The
        screened one is the check that the screened response is linear over the
        shifts. The bare one is the residual of the cubic (zero with four
        shifts); its linearity is in :attr:`bare_secants`.
        """
        return {"bare": self._fit(self.bare, False, self.bare_fit == "cubic")[1],
                "screened": self._fit(self.screened, True)[1]}

    @property
    def bare_offset(self) -> float:
        """``max |N_j(alpha -> 0) - N_j(ground)|`` of the bare fit, in electrons.

        The intercept of the bare fit minus the ground state: the ground state's
        residual seen through ``chi0`` (the first iteration of a restart at
        ``alpha = 0`` lands 1.7e-7 from the ground state on AlAs at ``conv_thr =
        1e-12``, 9.4e-7 on FeO), and, for a straight line, the even part of the
        bare response over the shifts. Neither enters the slope.
        """
        fit = self._fit(self.bare, False, self.bare_fit == "cubic")
        return float(np.max(np.abs(fit[2] - self.ground[None, :])))

    # -- matrices --------------------------------------------------------
    def _matrix(self, slopes) -> tuple[np.ndarray, float]:
        plan = self.plan
        n = plan.supercell
        index = {(a, tuple(c)): j for j, (a, c) in enumerate(zip(plan.site_atom, plan.site_cell))}
        row_of = {a: p for p, a in enumerate(self.perturbed)}
        size = len(plan.sites)
        chi = np.zeros((size, size))
        for i, (a, c) in enumerate(zip(plan.site_atom, plan.site_cell)):
            for j, (b, d) in enumerate(zip(plan.site_atom, plan.site_cell)):
                relative = tuple((dj - ci) % nk for dj, ci, nk in zip(d, c, n))
                chi[i, j] = slopes[row_of[a], index[(b, relative)]]
        asymmetry = float(np.max(np.abs(chi - chi.T)))
        return 0.5 * (chi + chi.T), asymmetry

    @property
    def chi0(self) -> np.ndarray:
        """The bare response matrix over the sites of the supercell, symmetrised, 1/eV."""
        return self._matrix(self.bare_slopes)[0]

    @property
    def chi(self) -> np.ndarray:
        """The screened response matrix, symmetrised, 1/eV."""
        return self._matrix(self.screened_slopes)[0]

    @property
    def asymmetry(self) -> dict:
        """``max |chi - chi^T|`` before the symmetrisation, for both matrices."""
        return {"bare": self._matrix(self.bare_slopes)[1],
                "screened": self._matrix(self.screened_slopes)[1]}

    def matrix(self, background: str | None = None) -> np.ndarray:
        """``chi0^-1 - chi^-1``, eV (with the background row and column if neutral)."""
        return hubbard_matrix(self.chi0, self.chi, background or self.background)

    def u(self, background: str | None = None) -> dict:
        """``{primitive atom: U}`` in eV, the diagonal on the sites of the first image.

        The keys count the atoms from 0, as ``SCFResult.hubbard_occupations``
        does; :meth:`summary` counts them from 1, as ``pw.x`` prints them.
        """
        if (background or self.background) == "neutral" and len(self.plan.sites) == 1:
            warnings.warn(
                "background = 'neutral' with one Hubbard site in the supercell: the shift "
                "then acts on every copy of the only site, the background is the only "
                "other place for the charge, and U comes out as a quarter of the value "
                "without it (AlAs: 0.908 against 3.633 eV). Use background = 'no' or a "
                "supercell with more than one Hubbard site", RuntimeWarning, stacklevel=2)
        diagonal = np.diag(self.matrix(background))
        return {a: float(diagonal[j]) for j, (a, c) in
                enumerate(zip(self.plan.site_atom, self.plan.site_cell)) if not any(c)}

    @property
    def U(self) -> dict:
        """:meth:`u` with this response's own ``background``."""
        return self.u()

    def summary(self) -> str:
        """The numbers to read, one line each, with the atoms counted from 1 as ``pw.x`` does."""
        lines = [f"supercell {self.plan.supercell}, {len(self.plan.sites)} Hubbard sites, "
                 f"background {self.background!r}"]
        res = self.residuals
        secants = self.bare_secants
        for p, atom in enumerate(self.perturbed):
            j = self.plan.sites.index(atom)
            odd = ", ".join(f"D({a:g}) = {d[p, j]:+.5f}" for a, d in secants.items())
            lines.append(
                f"atom {atom + 1}: chi0_II = {self.bare_slopes[p, j]:+.5f} 1/eV "
                f"({self.bare_fit}; {odd}), chi_II = {self.screened_slopes[p, j]:+.5f} 1/eV "
                f"(residual {res['screened'][p]:.1e} electrons)")
        lines.append(f"bare offset at alpha = 0: {self.bare_offset:.1e} electrons")
        for atom, value in self.U.items():
            lines.append(f"U(atom {atom + 1}) = {value:.4f} eV")
        return "\n".join(lines)


def _site_totals(traces, setup_atoms, sites, nspin) -> np.ndarray:
    """``N_j`` (both channels) of each site from per-slot, per-channel traces."""
    traces = np.asarray(traces, dtype=float)  # (nslot, nspin)
    per_atom = dict(zip(setup_atoms, traces.sum(axis=1) * (2.0 if nspin == 1 else 1.0)))
    return np.array([per_atom[s] for s in sites])


def require_alone_in_its_orbit(calculation, atoms) -> None:
    """Every operation of the run must send each perturbed atom onto itself.

    Otherwise the symmetrisation of ``ns`` averages the response of the
    perturbed atom with that of its images, which keeps the row sum and spoils
    the diagonal. The split species of :func:`plan_response` is what makes this
    hold; the guard is what says so.
    """
    from defuqumat.system.symmetry import atom_mapping

    system = calculation.system
    mapping = atom_mapping(system.cell, system.structure, calculation.symmetries)
    moved = [a for a in atoms if np.any(mapping[:, a] != a)]
    if moved:
        raise ValueError(
            f"atoms {moved} are mapped onto other atoms by operations of the run, so "
            "the symmetrisation of the occupation matrix would average the response of "
            "the perturbed atom with its images: give the perturbed atom a species of "
            "its own (plan_response does) or use nosym")


def hubbard_u_response(
    system,
    pwin: PwInput,
    pseudos,
    supercell=(1, 1, 1),
    alphas=DEFAULT_ALPHAS,
    *,
    background: str = "neutral",
    marker: float = MARKER_U,
    conv_thr: float = 1.0e-10,
    diago_thr_init: float = 1.0e-10,
    scf_options: dict | None = None,
    verbose: bool = False,
) -> HubbardResponse:
    """Measure ``chi0`` and ``chi`` in a supercell, and the ``U`` that follows.

    ``system`` is the primitive system built from ``pwin``, the primitive input
    (with a ``HUBBARD`` card naming the shells), and ``pseudos`` its datasets in
    species order. One ground state and
    ``len(alphas)`` perturbed runs per Hubbard atom of the primitive cell; see the
    module docstring for every step. ``scf_options`` go to each
    :func:`~defuqumat.scf.driver.run_scf` (the mixing, ``k_batch``...).
    """
    from defuqumat.scf.driver import Calculation, run_scf
    from defuqumat.system.builder import build_system

    from defuqumat.system.symmetry import require_no_spin_flip

    require_no_spin_flip(system, "the linear-response U")
    alphas = np.asarray([float(a) for a in alphas])
    if alphas.size < 2 or np.any(alphas == 0.0):
        raise ValueError("alphas: at least two nonzero shifts in eV (the bare line is fitted on them alone)")
    if background not in ("neutral", "no"):
        raise ValueError(f"background = {background!r}: 'neutral' or 'no'")
    if not np.allclose(np.sort(alphas), np.sort(-alphas)):
        warnings.warn(
            f"the shifts {alphas.tolist()} are not symmetric about zero, so the even part "
            "of the bare response (about 0.05 per eV^2 on FeO) enters its slope; give "
            "pairs +-a", RuntimeWarning, stacklevel=2)
    plan = plan_response(pwin, supercell, marker=marker)
    options = dict(scf_options or {})
    for name in ("starting_from", "diago_thr_init", "conv_thr"):
        if name in options:
            raise ValueError(f"{name} is set by the workflow; pass it as its own argument")
    datasets = tuple(pseudos[p] for p in plan.species_parent)

    gs_system = build_system(parse_pw_input(plan.ground))
    setup = {name: options[name] for name in _SETUP if name in options}
    gs_calc = Calculation(gs_system, datasets, **setup)
    perturbed = tuple(plan.perturbed_atoms)
    require_alone_in_its_orbit(gs_calc, [plan.perturbed_atoms[a][0] for a in perturbed])
    # No automatic checkpoint folder for the SCFs inside one workflow call
    # (memory plan, step 3b; step 3c gave folders to the three scans only); a checkpoint_dir the
    # caller names is unchanged.
    gs = run_scf(gs_system, datasets, calculation=gs_calc, conv_thr=conv_thr,
                 verbose=verbose,
                 **{**{k: v for k, v in options.items() if k not in _SETUP},
                    "auto_checkpoint": False})
    if not gs.converged:
        raise RuntimeError("the ground state of the linear-response U did not converge")
    atoms = tuple(gs.hubbard_setup.atoms)
    ground = _site_totals(np.einsum("snmm->ns", np.asarray(gs.ns)).real, atoms,
                          plan.sites, plan.nspin)
    nk = gs_system.kpoints.nk
    # The fill by translation needs the ground state to keep the period of the
    # primitive cell: the occupation of every image of an atom must be the same.
    spread = max(float(np.ptp(ground[np.asarray(plan.site_atom) == a]))
                 for a in set(plan.site_atom))
    if spread > max(1e-4, 100.0 * float(np.sqrt(conv_thr))):
        warnings.warn(
            f"the occupations of the images of one atom in the supercell differ by "
            f"{spread:.1e} in the ground state, so it has not kept the period of the "
            "primitive cell and the fill of the matrices by translation does not hold",
            RuntimeWarning, stacklevel=2)
    # The bare response is the first iteration, so the perturbed runs need one in
    # which ns is measured and nothing is solved before it: ``mixing_fixed_ns``
    # resets the measured ns to the starting one (every bare point is then the
    # ground state, and U came back as 1e16 eV on AlAs), and the Newton-Krylov
    # solver converges before its first recorded iteration (bare equal to
    # screened, U = 0). The ground state keeps what the input asks.
    forced = {"mixing_fixed_ns": 0, "scf_solver": "mixing"}
    changed = [f"{name} = {options[name]!r}" for name in forced
               if name in options and options[name] != forced[name]]
    if changed:
        warnings.warn(
            f"the perturbed runs of the linear-response U ignore {', '.join(changed)} "
            "and run the mixing loop with mixing_fixed_ns = 0, since the bare response "
            "is the occupation of their first iteration; the ground state used them",
            RuntimeWarning, stacklevel=2)
    perturbed_options = {**{k: v for k, v in options.items() if k != "scf_solver_options"},
                         **forced}

    shape = (len(perturbed), alphas.size, len(plan.sites))
    bare, screened = np.zeros(shape), np.zeros(shape)
    iterations = np.zeros(shape[:2], dtype=int)
    energies = np.zeros(shape[:2])
    for p, atom in enumerate(perturbed):
        for k, alpha in enumerate(alphas):
            system = build_system(parse_pw_input(plan.perturbed(atom, alpha)))
            if system.kpoints.nk != nk:
                raise RuntimeError(
                    "the perturbed run has another k-set than the ground state; the split "
                    "species should have given both the same group")
            result = run_scf(system, datasets, starting_from=gs, conv_thr=conv_thr,
                             diago_thr_init=diago_thr_init, verbose=verbose,
                             **{**perturbed_options, "auto_checkpoint": False})
            if not result.converged:
                raise RuntimeError(
                    f"the run with alpha = {alpha} eV on atom {atom} did not converge")
            bare[p, k] = _site_totals(result.history[0]["hubbard_traces"], atoms,
                                      plan.sites, plan.nspin)
            screened[p, k] = _site_totals(
                np.einsum("snmm->ns", np.asarray(result.ns)).real, atoms, plan.sites,
                plan.nspin)
            require_a_first_iteration(bare[p, k], ground, screened[p, k], alpha, atom)
            iterations[p, k] = result.iterations
            energies[p, k] = result.total_energy
            del result
    response = HubbardResponse(plan=plan, alphas=alphas, perturbed=perturbed, ground=ground,
                               bare=bare, screened=screened, background=background,
                               iterations=iterations, energies=energies,
                               ground_energy=float(gs.total_energy))
    diagonal = [(response.bare_slopes[p, plan.sites.index(a)],
                 response.screened_slopes[p, plan.sites.index(a)])
                for p, a in enumerate(perturbed)]
    if any(abs(c0) <= abs(c) for c0, c in diagonal):
        warnings.warn(
            "a bare response is not larger than the screened one on its own site "
            f"({diagonal}), so U comes out negative: the screening of the shift is "
            "not what the method measures", RuntimeWarning, stacklevel=2)
    return response


def require_a_first_iteration(bare, ground, screened, alpha, atom) -> None:
    """The first-iteration occupations must differ from the ground state's and the converged ones.

    Both coincidences are what a perturbed run looks like when its first
    recorded iteration is not the first diagonalisation at the ground state's
    potential: a reset of ``ns`` (``mixing_fixed_ns``) gives the ground state's,
    a solver that converges before it the converged ones. The bound, 1e-6 per eV
    of shift, is far below any response the method measures (AlAs, an
    insulator, gives 0.1 per eV).
    """
    floor = 1.0e-6 * abs(float(alpha))
    for name, other in (("the ground state's", ground), ("the converged run's", screened)):
        if float(np.max(np.abs(np.asarray(bare) - np.asarray(other)))) < floor:
            raise RuntimeError(
                f"the occupations of the first iteration with alpha = {alpha} eV on atom "
                f"{atom} equal {name}, so the run did not record the first "
                "diagonalisation at the ground state's potential and the bare response "
                "cannot be read from it")


# -- the same runs in pw.x --------------------------------------------------

def _tag(atom: int, k: int) -> str:
    return f"p{atom}_a{k}"


def write_pw_inputs(pwin: PwInput, directory, supercell=(1, 1, 1), alphas=DEFAULT_ALPHAS,
                    *, marker: float = MARKER_U, diago_thr_init: float = 1.0e-10,
                    conv_thr: float | None = None) -> ResponsePlan:
    """Write the ``pw.x`` inputs of the same measurement, and the plan beside them.

    ``gs.in`` is the ground state and ``p<atom>_a<k>.in`` the run with
    ``alphas[k]`` on primitive atom ``atom``, each to be started in a copy of the
    ground state's ``outdir`` (``startingpot = startingwfc = 'file'``).
    :func:`read_pw_outputs` reads the ``.out`` files back into a
    :class:`HubbardResponse`, through the same fit and inversion.
    """
    plan = plan_response(pwin, supercell, marker=marker)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    def with_conv(text):
        if conv_thr is None:
            return text
        parsed = parse_pw_input(text)
        namelists = {name: dict(values) for name, values in parsed.namelists.items()}
        namelists.setdefault("electrons", {})["conv_thr"] = float(conv_thr)
        return format_pw_input(PwInput(namelists=namelists, cards=parsed.cards))

    (directory / "gs.in").write_text(with_conv(plan.ground))
    for atom in plan.perturbed_atoms:
        for k, alpha in enumerate(alphas):
            (directory / f"{_tag(atom, k)}.in").write_text(with_conv(
                plan.perturbed(atom, alpha, pw=True, diago_thr_init=diago_thr_init)))
    (directory / "plan.json").write_text(json.dumps(
        {"plan": plan.to_json(), "alphas": [float(a) for a in alphas]}, indent=1))
    return plan


#: ``write_ns``: ``Tr[ns(  3)] (up, down, total) = ...`` in 7.5, ``atom    3
#: Tr[ns(na)] (up, down, total) = ...`` in the older outputs of the test suite;
#: ``nspin = 1`` prints the total alone.
_TRACE = re.compile(r"(?:atom\s+(\d+)\s+)?Tr\[ns\((?:\s*(\d+)|na)\)\]"
                    r"\s*(?:\(up, down, total\))?\s*=\s*(.*)")


def _pw_blocks(text: str):
    """``(first, last, energy)``: site totals at iteration 1 and at the end, from a ``pw.x`` output.

    A trace printed after ``iteration #  1`` and before ``iteration #  2`` is the
    first iteration's (the last one printed, if the first diagonalisation was
    redone); one printed after ``End of self-consistent calculation`` is the
    converged one. Atoms count from 0.
    """
    blocks = {"first": {}, "end": {}}
    stage, energy = "start", None
    for line in text.splitlines():
        if "iteration #" in line:
            number = int(line.split("#")[1].split()[0])
            stage = "first" if number == 1 else "later"
        elif "End of self-consistent calculation" in line:
            stage = "end"
        elif line.startswith("!") and "total energy" in line:
            energy = float(line.split("=")[1].split()[0])
        else:
            match = _TRACE.search(line)
            if match and stage in blocks:
                numbers = [float(x) for x in match.group(3).split()]
                blocks[stage][int(match.group(1) or match.group(2)) - 1] = numbers[-1]
    return blocks["first"], blocks["end"], energy


def read_pw_outputs(directory, background: str = "neutral") -> HubbardResponse:
    """The :class:`HubbardResponse` of the ``pw.x`` runs that :func:`write_pw_inputs` wrote.

    The traces are those ``pw.x`` prints, five decimals, so a slope over shifts of
    0.05 eV is known to about 1e-4 per eV from them.
    """
    directory = Path(directory)
    data = json.loads((directory / "plan.json").read_text())
    plan = ResponsePlan.from_json(data["plan"])
    alphas = np.asarray(data["alphas"])
    _, ground_last, ground_energy = _pw_blocks((directory / "gs.out").read_text())
    ground = np.array([ground_last[s] for s in plan.sites])
    perturbed = tuple(plan.perturbed_atoms)
    shape = (len(perturbed), alphas.size, len(plan.sites))
    bare, screened, energies = np.zeros(shape), np.zeros(shape), np.zeros(shape[:2])
    for p, atom in enumerate(perturbed):
        for k in range(alphas.size):
            first, last, energy = _pw_blocks((directory / f"{_tag(atom, k)}.out").read_text())
            if not first or not last:
                raise ValueError(f"{_tag(atom, k)}.out has no first-iteration or final traces")
            bare[p, k] = [first[s] for s in plan.sites]
            screened[p, k] = [last[s] for s in plan.sites]
            energies[p, k] = energy
    return HubbardResponse(plan=plan, alphas=alphas, perturbed=perturbed, ground=ground,
                           bare=bare, screened=screened, background=background,
                           energies=energies, ground_energy=ground_energy)
