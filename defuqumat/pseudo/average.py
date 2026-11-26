"""A fully-relativistic dataset in a run without spin-orbit coupling: ``average_pp``.

A fully-relativistic file carries, for every ``l > 0``, two sets of projectors,
one for ``j = l - 1/2`` and one for ``j = l + 1/2``. A run without spin-orbit
coupling has no place for that distinction, so ``pw.x`` turns the dataset into a
scalar-relativistic one before anything is built from it:
``PW/src/setup.f90:313-320`` calls ``average_pp`` in the *else* branch of
``IF (lspinorb)``, so **every** run without spin-orbit coupling gets it -- an
ordinary ``nspin = 1`` run above all, which is the common way to pick a ``rel-``
dataset off a table by accident -- and ``read_file_new.f90:304`` calls it again,
under the same condition, before ``projwfc.x`` or any other post-processing code
builds anything.

What it does, transcribed from ``PW/src/average_pp.f90``:

* **the projectors** of each ``(l, j = l - 1/2)``, ``(l, j = l + 1/2)`` pair,
  which must be adjacent in the file, become one projector
  ``beta_l = [(l+1) sqrt(D_+/D_l) beta_+ + l sqrt(D_-/D_l) beta_-] / (2l+1)``
  with ``D_l = [(l+1) D_+ + l D_-] / (2l+1)``, the ``2j+1``-weighted average of
  the two diagonal coefficients. The weights are the degeneracies of the two
  ``j`` shells, ``2l+2`` and ``2l``, and the ``sqrt(D)`` inside the sum is what
  makes the product ``D_l beta_l beta_l`` the weighted mean of the two
  ``sqrt(D) beta`` amplitudes, squared;
* **the atomic orbitals** of each ``(l, j)`` pair become
  ``chi_l = [(l+1) chi_+ + l chi_-] / (2l+1)``, after the read-time
  renormalisation (``upf_check_atwfc_norm`` runs in ``readpp``, before
  ``setup``) and **not** renormalised again, so the averaged ``chi`` has a norm
  slightly below one where the two ``j`` orbitals differ, as in ``pw.x``;
* ``l = 0`` projectors and orbitals are copied as they are.

**Why the projectors are refitted rather than given an averaged D.** Averaging
``D`` alone leaves ``D_bar [P_{l-1/2}(beta_-) + P_{l+1/2}(beta_+)]``, a sum of
two ``j``-shell projectors on two *different* radial functions, which is not
spin-diagonal and is not a scalar-relativistic potential
(:func:`defuqumat.pseudo.spinorbit.spin_trace` has the measurement). And using
the ten ``j``-resolved projectors as though they were ``l``-resolved ones, which
is what this code did before the transform and before the refusal that replaced
it, converged and reported a total energy wrong by **20 Ry** on rhombohedral BN
with ONCVPSP's B and N.

Three things ``average_pp`` leaves alone, and what is done with them here:

* ``oc`` and ``els``, the occupation and label of each orbital, keep the values
  at their *old* positions in ``pw.x``: after the merge, orbital ``n`` carries
  the occupation and the label of the file's orbital ``n``, which on
  ``Ni.rel-pbe-nc-dojo`` gives the ``3d`` shell the ``3p`` label and the ``4s``
  the ``3d`` one. In ``pw.x`` only the sign of ``oc`` is read outside DFT+U
  (``oc >= 0`` makes an atomic wavefunction and a ``projwfc.x`` column), and
  DFT+U is refused with this transform. So here the merged orbital carries its
  own label, the **sum** of the pair's occupations as its size, and the sign
  of ``pw.x``'s stale ``oc(n)`` (:func:`_shell_occupation`), which keeps every
  count equal to ``pw.x``'s. Every orbital of the committed relativistic
  datasets has ``oc >= 0``, where this is simply the sum;
* ``kbeta``, each projector's own cutoff, is not updated; ``kkbeta``, the one
  the form factors integrate to, cannot change, since every old projector
  enters exactly one new one. Here the merged projector takes the larger of its
  pair's cutoffs, and :func:`average_pp` asserts that ``kkbeta`` is unchanged;
* only the **diagonal** of ``dion`` is written; the off-diagonal entries keep
  their old positions in the smaller matrix. For a diagonal ``D`` (all four
  committed relativistic norm-conserving files) they are zero either way. A non-diagonal
  ``D`` is refused by name rather than given a coupling between merged
  projectors that nobody constructed.

Refused, by name: an ultrasoft or PAW dataset (``tvanp``) and any run with
DFT+U, which is ``average_pp.f90:33-34`` -- ``lda_plus_u`` is a property of the
run, so a Hubbard U on *another* species refuses as well -- and the cases where
the Fortran would produce a NaN or a wrong pairing (``D_+/D_l < 0``, a pair
that is not adjacent, ``wrong beta functions``), which ``pw.x`` stops on or
silently propagates.

The transform is a function of the file only: host NumPy on the radial tables,
once per dataset, and memoised by identity, so every :class:`~defuqumat.scf.
driver.Calculation` of a run sees the **same** averaged object. That matters
because a :class:`~defuqumat.pseudo.upf.Pseudopotential` hashes by identity and
is a static field of the compiled paths; a fresh object per construction would
compile everything again.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np

from defuqumat.pseudo.upf import AtomicOrbital, Projector, Pseudopotential

__all__ = ["average_pp", "datasets_for_run", "average_pp_refusal"]

#: The Fortran's ``1.D-7`` on ``j - l -+ 1/2``.
_J_TOLERANCE = 1.0e-7


def _is_upper(l: int, j: float) -> bool:
    """``j = l + 1/2``."""
    return abs(j - l - 0.5) < _J_TOLERANCE


def _is_lower(l: int, j: float) -> bool:
    """``j = l - 1/2``."""
    return abs(j - l + 0.5) < _J_TOLERANCE


def _pair(items, nbe: int, what: str, path) -> tuple[int, int]:
    """``(ind, ind1)``: the ``j = l + 1/2`` and ``j = l - 1/2`` members at ``nbe``.

    ``average_pp`` takes the partner of entry ``nbe`` to be entry ``nbe + 1`` and
    stops on ``wrong beta functions`` (or ``chi``) when its ``j`` is not the
    other one. It does not check that the partner has the same ``l``; that is
    checked here as well, since a merge across two ``l`` is not a projector of
    either.
    """
    first = items[nbe]
    l = first.l
    if nbe + 1 >= len(items):
        raise ValueError(
            f"{path}: average_pp: the {what} {nbe + 1} (l = {l}, j = {first.j}) has "
            "no partner after it; the two j = l +- 1/2 members of a shell must be "
            f"adjacent (wrong {what} functions)"
        )
    second = items[nbe + 1]
    if second.l != l:
        raise ValueError(
            f"{path}: average_pp: the {what}s {nbe + 1} and {nbe + 2} pair l = {l} "
            f"with l = {second.l}; the two j = l +- 1/2 members of a shell must be "
            f"adjacent (wrong {what} functions)"
        )
    if _is_lower(l, first.j):
        if not _is_upper(second.l, second.j):
            raise ValueError(
                f"{path}: average_pp: {what} {nbe + 1} has j = l - 1/2 and the next "
                f"one j = {second.j}, not l + 1/2 (wrong {what} functions)"
            )
        return nbe + 1, nbe
    if not _is_lower(second.l, second.j):
        raise ValueError(
            f"{path}: average_pp: {what} {nbe + 1} has j = {first.j} and the next "
            f"one j = {second.j}; one of the pair must be l - 1/2 (wrong {what} "
            "functions)"
        )
    return nbe, nbe + 1


def _kept(items) -> int:
    """The first loop of each half: drop every ``l > 0, j = l + 1/2`` entry."""
    return sum(1 for item in items if not (item.l != 0 and _is_upper(item.l, item.j)))


def _average_projectors(pseudo: Pseudopotential):
    """``average_pp.f90``'s ``beta`` half: the merged projectors and ``D``."""
    projectors = pseudo.projectors
    dion = np.asarray(pseudo.dij)
    path = pseudo.path or pseudo.element
    off_diagonal = dion - np.diag(np.diag(dion))
    if np.any(off_diagonal != 0.0):
        raise NotImplementedError(
            f"{path}: average_pp writes only the diagonal of D and leaves the "
            "off-diagonal entries at their old positions in the smaller matrix; "
            "this fully-relativistic dataset has a non-diagonal D, where that "
            "couples merged projectors nobody constructed. Not reproduced: use "
            "lspinorb = .true., or a scalar-relativistic dataset"
        )
    nbeta = _kept(projectors)
    merged: list[Projector] = []
    diagonal = np.zeros(nbeta, dtype=dion.dtype)
    nbe = 0
    for nb in range(nbeta):
        first = projectors[nbe]
        l = first.l
        if l != 0:
            ind, ind1 = _pair(projectors, nbe, "beta", path)
            d_up, d_down = dion[ind, ind], dion[ind1, ind1]
            vionl = ((l + 1.0) * d_up + l * d_down) / (2.0 * l + 1.0)
            ratio_up = d_up / vionl if vionl != 0.0 else -1.0
            ratio_down = d_down / vionl if vionl != 0.0 else -1.0
            if ratio_up < 0.0 or ratio_down < 0.0:
                raise NotImplementedError(
                    f"{path}: average_pp: the l = {l} pair {ind1 + 1}, {ind + 1} "
                    f"has D = {d_down:.6g} and {d_up:.6g}, whose weighted mean "
                    f"{vionl:.6g} does not share both signs, so sqrt(D/D_l) is not "
                    "real (pw.x would carry a NaN). Use lspinorb = .true., or a "
                    "scalar-relativistic dataset"
                )
            upper, lower = projectors[ind], projectors[ind1]
            beta_up, beta_down = np.asarray(upper.beta), np.asarray(lower.beta)
            if beta_up.shape != beta_down.shape:
                raise ValueError(
                    f"{path}: average_pp: the projectors {ind1 + 1} and {ind + 1} "
                    "are tabulated on meshes of different length"
                )
            beta = ((l + 1.0) * np.sqrt(ratio_up) * beta_up
                    + l * np.sqrt(ratio_down) * beta_down) / (2.0 * l + 1.0)
            merged.append(Projector(
                l=l, beta=beta,
                cutoff_index=max(upper.cutoff_index, lower.cutoff_index),
                label=lower.label or upper.label,
            ))
            diagonal[nb] = vionl
            nbe += 1
        else:
            merged.append(replace(first, j=None))
            diagonal[nb] = dion[nbe, nbe]
        nbe += 1
    return tuple(merged), np.diag(diagonal)


def _shell_occupation(own: float, stale: float) -> float:
    """The merged orbital's occupation: its own size, ``pw.x``'s sign.

    ``average_pp`` leaves ``oc`` where it was, so ``pw.x``'s orbital ``nb``
    after the merge carries the file's ``oc(nb)`` (``stale``), whatever orbital
    now sits there. Outside DFT+U, which is refused with this transform, only
    its sign is ever read: ``oc >= 0`` is what counts an atomic wavefunction in
    ``n_atom_wfc`` and what makes a column of ``projwfc.x``. So the sign is
    taken from ``stale``, which keeps every such count equal to ``pw.x``'s, and
    the size is the shell's own (``own``, the pair's sum), which is the only
    number a reader of the field could want. On every orbital of the committed
    files both are positive and the result is ``own``.
    """
    if stale < 0.0:
        return stale
    return max(own, 0.0)


def _average_orbitals(pseudo: Pseudopotential):
    """``average_pp.f90``'s ``chi`` half: the merged atomic orbitals."""
    orbitals = pseudo.orbitals
    if not orbitals:
        return ()
    path = pseudo.path or pseudo.element
    merged: list[AtomicOrbital] = []
    nbe = 0
    for nb in range(_kept(orbitals)):
        first = orbitals[nbe]
        stale = orbitals[nb].occupation  # pw.x's oc(nb) after the merge
        l = first.l
        if l != 0:
            ind, ind1 = _pair(orbitals, nbe, "chi", path)
            upper, lower = orbitals[ind], orbitals[ind1]
            chi = ((l + 1.0) * np.asarray(upper.chi)
                   + l * np.asarray(lower.chi)) / (2.0 * l + 1.0)
            if upper.occupation >= 0.0 and lower.occupation >= 0.0:
                own = upper.occupation + lower.occupation
            else:
                own = min(upper.occupation, lower.occupation)
            merged.append(AtomicOrbital(
                l=l, occupation=_shell_occupation(own, stale), chi=chi,
                label=upper.label or lower.label,
            ))
            nbe += 1
        else:
            merged.append(replace(
                first, j=None, occupation=_shell_occupation(first.occupation, stale)))
        nbe += 1
    return tuple(merged)


@lru_cache(maxsize=None)
def average_pp(pseudo: Pseudopotential) -> Pseudopotential:
    """The scalar-relativistic dataset ``pw.x`` runs a relativistic file as.

    ``PW/src/average_pp.f90`` for one norm-conserving species; see the module
    docstring for the arithmetic and for what is deliberately not copied.
    Memoised on the identity of ``pseudo``, so the averaged dataset of one file
    is one object for the whole process. A dataset without ``has_so`` is
    returned as it is.
    """
    if not pseudo.has_so:
        return pseudo
    if pseudo.is_ultrasoft:
        raise NotImplementedError(average_pp_refusal(pseudo, hubbard=False))
    projectors, dij = _average_projectors(pseudo)
    orbitals = _average_orbitals(pseudo)
    averaged = replace(
        pseudo,
        projectors=projectors,
        dij=dij,
        orbitals=orbitals,
        header={**pseudo.header, "has_so": "F",
                "number_of_proj": str(len(projectors)),
                "number_of_wfc": str(len(orbitals))},
        averaged_from=pseudo,
    )
    if averaged.kkbeta != pseudo.kkbeta:
        raise AssertionError(
            f"average_pp moved kkbeta from {pseudo.kkbeta} to {averaged.kkbeta}; "
            "every projector enters exactly one merged one, so it cannot"
        )
    return averaged


def average_pp_refusal(pseudo: Pseudopotential, hubbard: bool) -> str | None:
    """Why ``pw.x`` refuses to average ``pseudo`` (``average_pp.f90:33-34``).

    ``None`` when it does not. ``hubbard`` is whether the *run* has a Hubbard
    term: the Fortran tests ``lda_plus_u``, which is run-wide, inside the loop
    over relativistic species.
    """
    if pseudo.is_ultrasoft:
        kind = "PAW" if pseudo.is_paw else "ultrasoft"
        return (
            f"{pseudo.element}: this is a fully-relativistic {kind} dataset "
            "(has_so, a PP_SPIN_ORB section) and the run has no spin-orbit "
            "coupling. QE refuses this pair too (average_pp.f90:33, 'Fully "
            "relativistic PPs, need spin-orbit calc.'): its j-averaging merges "
            "the two j = l +- 1/2 projectors of a shell into one, which an "
            "augmented dataset cannot take without its Q_ij being merged as "
            "well. Use lspinorb = .true., or a scalar-relativistic dataset"
        )
    if hubbard:
        return (
            f"{pseudo.element}: this is a fully-relativistic dataset (has_so, a "
            "PP_SPIN_ORB section) in a DFT+U run without spin-orbit coupling. QE "
            "refuses this pair (average_pp.f90:33 tests lda_plus_u, whichever "
            "species carries the U), so there is no reference to hold the "
            "j-averaged Hubbard projectors to, and average_pp leaves the "
            "orbitals' occupations at the file's old positions, which the "
            "Hubbard manifold reads. Use lspinorb = .true., or a "
            "scalar-relativistic dataset"
        )
    return None


def datasets_for_run(system, pseudos, *, refuse: bool = True) -> tuple:
    """The datasets a run on ``system`` uses: ``setup.f90``'s ``average_pp`` step.

    Without ``lspinorb`` every fully-relativistic dataset is replaced by its
    :func:`average_pp`; with it, an averaged dataset handed in is replaced by
    the file's (:attr:`~defuqumat.pseudo.upf.Pseudopotential.averaged_from`),
    so the result depends on the run and the files and not on which of the two
    forms the caller held. Idempotent, and the same objects on every call.

    ``refuse=False`` leaves a refused dataset as it is instead of raising, for a
    caller that only prepares (:class:`~defuqumat.calculator.Calculator`): the
    :class:`~defuqumat.scf.driver.Calculation` that would use it raises. That
    covers both kinds of refusal, ``pw.x``'s own (ultrasoft, PAW, a Hubbard
    term) and the file-shape ones :func:`average_pp` raises itself (a
    non-diagonal ``D``, a ratio of opposite sign, a pair that is not one).

    An already-averaged dataset is kept as it is in a run without
    ``lspinorb``, never swapped for the cached average of its file, so a copy
    made with ``dataclasses.replace`` keeps its changes.
    """
    lspinorb = bool(getattr(system, "lspinorb", False))
    hubbard = getattr(system, "hubbard", None) is not None
    prepared = []
    for pseudo in pseudos:
        averaged_from = getattr(pseudo, "averaged_from", None)
        if averaged_from is not None:
            prepared.append(averaged_from if lspinorb else pseudo)
            continue
        source = pseudo
        if lspinorb or not getattr(source, "has_so", False):
            prepared.append(source)
            continue
        reason = average_pp_refusal(source, hubbard)
        if reason is not None:
            if refuse:
                raise NotImplementedError(reason)
            prepared.append(source)
            continue
        if refuse:
            prepared.append(average_pp(source))
            continue
        try:
            prepared.append(average_pp(source))
        except (NotImplementedError, ValueError):
            prepared.append(source)
    # The caller's own tuple when nothing changed, so that a tuple shared
    # between calculators stays one object (``Calculator._derived``).
    if isinstance(pseudos, tuple) and all(a is b for a, b in zip(prepared, pseudos)):
        return pseudos
    return tuple(prepared)
