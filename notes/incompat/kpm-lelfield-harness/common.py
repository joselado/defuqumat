"""Shared pieces of the P207 plan probes (KPM traces with lelfield's H_E).

Imported by every probe after ``sys.path`` holds the worktree. Nothing here changes
code under ``defuqumat/``: the term is attached to a Hamiltonian with ``eqx.tree_at``
inside the probe, as the SCF loop does (``scf/driver.py`` near 10117).

The hand-built ``H_E`` (:func:`hand_term`) is the second reference: it shares the states
and nothing else with ``BerryFieldSetup.term`` -- its own string neighbours from the
crystal coordinates, its own Miller matching (a Python dict on each row's Miller
indices from ``planewaves.indices``), its own ``M``, inverse, duals and ``fact``,
written from QE's ``h_epsi_her_set.f90`` formulas as the module docstring states them.
Norm-conserving only.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T0 = time.time()


def stamp():
    return f"[t={time.time() - T0:.0f}s]"


def setup(root):
    root = Path(root).resolve()
    sys.path.insert(0, str(root))
    import defuqumat

    print("defuqumat from", defuqumat.__file__, flush=True)
    assert str(root) in defuqumat.__file__, "imports the main checkout, not the worktree"
    return root


def text_of(root, name, swaps=()):
    path = Path(name) if Path(name).is_absolute() else None
    if path is None:
        for base in (HERE, Path(root) / "tests" / "data" / "qe"):
            if (base / name).exists():
                path = base / name
                break
    text = path.read_text()
    for old, new in swaps:
        assert old in text, old
        text = text.replace(old, new)
    return text


def calculation_of(root, text):
    from defuqumat.io.pwin import parse_pw_input
    from defuqumat.pseudo import read_upf
    from defuqumat.scf.driver import Calculation
    from defuqumat.system.builder import build_system

    system = build_system(parse_pw_input(text))
    pseudo = Path(root) / "tests" / "data" / "pseudo"
    pseudos = tuple(read_upf(pseudo / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos), system, pseudos


def attach(hamiltonian, term):
    import equinox as eqx

    return eqx.tree_at(lambda h: h.berry, hamiltonian, term, is_leaf=lambda x: x is None)


def dense_blocks(hamiltonian, nk, overlap=False):
    """Per k: ``(H_live, S_live or None, live)`` from ``matrix(ik)`` (which adds ``berry.matrix``)."""
    from defuqumat.kpm.moments import live_mask

    mask = np.asarray(live_mask(hamiltonian))
    out = []
    for ik in range(nk):
        live = mask[ik]
        m = np.asarray(hamiltonian.matrix(ik))[np.ix_(live, live)]
        s = (np.asarray(hamiltonian.overlap_matrix(ik))[np.ix_(live, live)]
             if overlap else None)
        out.append((m, s, live))
    return out


def eig(m, s=None):
    import scipy.linalg

    if s is None:
        return np.linalg.eigh(m)
    return scipy.linalg.eigh(m, s)


def dense_states(blocks, nbnd, ndim):
    """``(1, nk, nbnd, ndim)`` lowest eigenvectors on the padded layout, and their energies."""
    nk = len(blocks)
    u = np.zeros((1, nk, nbnd, ndim), dtype=complex)
    e = np.zeros((nk, nbnd))
    for ik, (m, s, live) in enumerate(blocks):
        w, v = eig(m, s)
        u[0, ik][:, live] = v[:, :nbnd].T
        e[ik] = w[:nbnd]
    return u, e


def chebyshev(energies, centre, half, n):
    x = (np.asarray(energies) - centre) / half
    assert np.all(np.abs(x) < 1.0), (x.min(), x.max())
    return np.cos(np.arange(n)[None, :] * np.arccos(x)[:, None])


def dense_dos_moments(blocks, weights, centre, half, n):
    total = np.zeros(n)
    for w, (m, s, _) in zip(weights, blocks):
        total += w * chebyshev(eig(m, s)[0], centre, half, n).sum(axis=0)
    return total


def report(label, route, reference, arms=()):
    """One line: max |route - reference| and relative to max |reference|; each arm likewise."""
    route, reference = np.asarray(route), np.asarray(reference)
    scale = np.abs(reference).max()
    line = (f"{label}: |route - ref| {np.abs(route - reference).max():.3e} "
            f"of max |ref| {scale:.4g}")
    for name, arm in arms:
        arm = np.asarray(arm)
        diff = np.abs(arm - reference)
        line += f"; arm {name}: {diff.max():.3e}"
        if diff.ndim == 1 and diff.shape[0] > 3:
            line += f" (n=0,1,2: {diff[0]:.1e} {diff[1]:.1e} {diff[2]:.1e})"
    print(stamp(), line, flush=True)
    return float(np.abs(route - reference).max())


# --- the hand-built H_E --------------------------------------------------------


def _rows_of(calculation, ik, component, up_rows_only=False):
    nk = calculation.system.kpoints.nk
    if getattr(calculation, "spiral", False) and not up_rows_only:
        return ik + component * nk
    return ik


def hand_term(calculation, u, efield=None, up_rows_only=False):
    """``[(nk) dense H_E on the padded ndim]`` from states ``u`` ``(nk, nocc, ndim)``, numpy only."""
    system = calculation.system
    cell = system.cell
    gdir, nppstr = system.berry_field[0], system.berry_field[1]
    efield = system.berry_field[2] if efield is None else efield
    kcrystal = np.asarray(system.kpoints.crystal(cell), dtype=float)
    nk = kcrystal.shape[0]
    npol = int(system.npol)
    indices = np.asarray(calculation.basis.planewaves.indices)
    mask = np.asarray(calculation.basis.planewaves.mask)
    gmiller = np.asarray(calculation.basis.smooth.miller)
    npwx = indices.shape[1]
    tables = []
    for row in range(indices.shape[0]):
        table = {}
        for ig in range(npwx):
            if mask[row, ig]:
                table[tuple(int(x) for x in gmiller[indices[row, ig]])] = ig
        tables.append(table)

    step = np.zeros(3)
    step[gdir] = 1.0 / nppstr

    def neighbour(ik, sign):
        target = kcrystal[ik] + sign * step
        for jk in range(nk):
            shift = target - kcrystal[jk]
            if np.allclose(shift, np.round(shift), atol=1e-6):
                return jk, np.round(shift).astype(int)
        raise ValueError("no neighbour on the string")

    def gathered(ik, jk, shift):
        """u_{k + dk}(G) on k's sphere = u_{k'}(G + G0), with k + dk = k' + G0."""
        out = np.zeros((u.shape[1], npol * npwx), dtype=complex)
        for c in range(npol):
            r_here = _rows_of(calculation, ik, c, up_rows_only)
            r_there = _rows_of(calculation, jk, c, up_rows_only)
            for ig in range(npwx):
                if not mask[r_here, ig]:
                    continue
                g = tuple(int(x) for x in gmiller[indices[r_here, ig]] + shift)
                jg = tables[r_there].get(g)
                if jg is not None:
                    out[:, c * npwx + ig] = u[jk][:, c * npwx + jg]
        return out

    length = float(np.linalg.norm(np.asarray(cell.at)[gdir]))
    fact = -1j * efield * np.sqrt(2.0) * length * nppstr / (4.0 * np.pi)
    terms = []
    for ik in range(nk):
        jp, sp = neighbour(ik, +1)
        jm, sm = neighbour(ik, -1)
        plus, minus = gathered(ik, jp, sp), gathered(ik, jm, sm)
        here = u[ik]
        m_plus = here.conj() @ plus.T
        m_minus = here.conj() @ minus.T
        e_plus = np.linalg.inv(m_plus).T @ plus
        e_minus = np.linalg.inv(m_minus).T @ minus
        a = fact * (e_minus - e_plus)
        terms.append(np.einsum("ng,nh->gh", a, here.conj())
                     + np.einsum("ng,nh->gh", here, a.conj()))
    return terms
