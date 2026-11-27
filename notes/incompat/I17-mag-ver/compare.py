"""Verifier's comparison: the symmetrised wedge against its closed grid, under several rules.

usage: compare.py <wedge.in> <wedge.npz> <closed.npz>

Every rule is contracted here, in numpy, from the wedge's raw amplitudes ``proj0``:

- ``code``: the tables ``build_projection_symmetry(..., domag=True)`` hands the projection
  (the change under test);
- ``mine``: the unitary tables of the same group with ``t_rev`` stripped, and the row of
  each time-reversed operation replaced by hand with the one of the ``-m_j`` partner;
- ``unitary``: the time-reversed operations treated as unitary (the stripped group's tables);
- ``own-atom``: ``mine``, but a time-reversed operation gathers from the column's own atom;
- ``kramers``: ``mine`` plus the nonmagnetic ``m_j``/``-m_j`` average on top;
- ``none``: ``|proj0|^2``, no symmetrisation.

The charge of column ``c`` is ``sum_k sum_n wg[k, n] p[k, c, n]``; the closed grid's is
``|proj0|^2`` summed the same way.
"""
import sys
from pathlib import Path

import numpy as np

import defuqumat
from defuqumat import Calculator
from defuqumat.projwfc import projections as P
from defuqumat.system.symmetry import Symmetries

print("defuqumat from", defuqumat.__file__, flush=True)
case, wedge_file, closed_file = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
repo = Path(defuqumat.__file__).resolve().parents[1]
wedge, closed = np.load(wedge_file), np.load(closed_file)

calc = Calculator.from_file(case, pseudo_dir=repo / "tests/data/pseudo")
system = calc.system
sym = system.symmetry_group()
assert np.array_equal(np.asarray(sym.rotation_array()), wedge["rotations"])
assert np.array_equal(np.asarray(sym.t_rev_array()), wedge["t_rev"])
t_rev = wedge["t_rev"] == 1
irt = wedge["irt"]
nsym = sym.nsym
channels = P.projection_channels(calc.pseudos, system.structure, True, True)
assert len(channels) == wedge["proj0"].shape[1]
assert np.allclose(wedge["labels"], [(c.atom, c.wfc, c.l, c.j, c.mj, c.index, c.m)
                                     for c in channels])

code = P.build_projection_symmetry(channels, system.cell, system.structure, sym,
                                   domag=True)
stripped = Symmetries(rotations=sym.rotations, translations=sym.translations)
unitary = P.build_projection_symmetry(channels, system.cell, system.structure,
                                      stripped, domag=True)
idx_u, co_u = np.asarray(unitary.indices), np.asarray(unitary.coefficients)
idx_c, co_c = np.asarray(code.indices), np.asarray(code.coefficients)

# The -m_j partner and the first column of each shell, from the channel labels only.
shell_start, partner = {}, np.arange(len(channels))
for c in channels:
    shell_start.setdefault((c.atom, c.wfc, c.l, c.j), c.index)
for c in channels:
    size = int(round(2 * c.j + 1))
    partner[c.index] = shell_start[(c.atom, c.wfc, c.l, c.j)] + size - 1 - c.m

idx_m, co_m = idx_u.copy(), co_u.copy()
for s in np.flatnonzero(t_rev):
    co_m[s] = co_u[s, partner]
idx_own = idx_m.copy()
for s in np.flatnonzero(t_rev):
    for c in channels:
        image = shell_start[(int(irt[s, c.atom]), c.wfc, c.l, c.j)]
        own = shell_start[(c.atom, c.wfc, c.l, c.j)]
        idx_own[s, c.index] = idx_m[s, c.index] - image + own

print(f"group: nsym={nsym}, t_rev={int(t_rev.sum())}, "
      f"t_rev rows of irt={sorted({tuple(r) for r in irt[t_rev]})}")
print(f"code tables vs mine: indices equal={np.array_equal(idx_c, idx_m)}, "
      f"coefficients max diff={np.abs(co_c - co_m).max():.1e}")


def contract(indices, coefficients, proj0):
    """(1/nsym) sum_s |sum_j coefficient proj0[index]|^2, per k."""
    work = np.einsum("scj,kscjn->kscn", coefficients, proj0[:, indices])
    return (np.abs(work) ** 2).mean(axis=1)


proj0 = wedge["proj0"]
rules = {
    "code": contract(idx_c, co_c, proj0),
    "mine": contract(idx_m, co_m, proj0),
    "unitary": contract(idx_u, co_u, proj0),
    "own-atom": contract(idx_own, co_m, proj0),
    "none": np.abs(proj0) ** 2,
}
rules["kramers"] = 0.5 * (rules["mine"] + rules["mine"][:, partner])
# A phase per (operation, output column), which is what a fractional translation's
# e^{-i (S k).f} or the eta(m_j) of time reversal would add: a null by construction.
phases = np.exp(2j * np.pi * np.random.default_rng(3).random(co_c.shape[:2]))[..., None]
rules["phase"] = contract(idx_c, co_c * phases, proj0)
print(f"a phase per (operation, column) moves the code's projections by "
      f"{np.abs(rules['phase'] - rules['code']).max():.1e}")
print(f"wedge, code's rule: max|q(m_j) - q(-m_j)| = "
      f"{np.abs(np.einsum('kn,kcn->c', wedge['wg'], rules['code'])[partner] - np.einsum('kn,kcn->c', wedge['wg'], rules['code'])).max():.2e}")
print(f"public path vs my contraction of the code's tables: "
      f"{np.abs(wedge['public'] - rules['code']).max():.1e}")


def charges(p, wg):
    return np.einsum("kn,kcn->c", wg, p)


q_closed = charges(np.abs(closed["proj0"]) ** 2, closed["wg"])
print(f"energy: wedge {float(wedge['energy']):.10f} closed {float(closed['energy']):.10f} "
      f"diff {float(wedge['energy']) - float(closed['energy']):.1e} Ry")
print(f"moment: wedge {wedge['moment']} closed {closed['moment']} "
      f"diff {np.abs(wedge['moment'] - closed['moment']).max():.1e}")
print(f"electrons: wedge {wedge['wg'].sum():.6f} closed {closed['wg'].sum():.6f}; "
      f"sum of column charges, closed {q_closed.sum():.6f}")
print(f"scale, closed max|q(m_j) - q(-m_j)| = {np.abs(q_closed - q_closed[partner]).max():.2e}")
atoms = sorted({c.atom for c in channels})
if len(atoms) == 2:
    # On a compensated pair the moment of B is that of A reversed, so q_A(m_j) = q_B(-m_j).
    a_cols = [c.index for c in channels if c.atom == atoms[0]]
    b_of = {(c.wfc, c.l, c.j, c.m): c.index for c in channels if c.atom == atoms[1]}
    cross = [abs(q_closed[c.index] - q_closed[b_of[(c.wfc, c.l, c.j,
                                                    int(round(2 * c.j)) - c.m)]])
             for c in channels if c.atom == atoms[0]]
    same = [abs(q_closed[c.index] - q_closed[b_of[(c.wfc, c.l, c.j, c.m)]])
            for c in channels if c.atom == atoms[0]]
    print(f"closed grid: max|q_A(m_j) - q_B(-m_j)| = {max(cross):.2e}, "
          f"max|q_A(m_j) - q_B(m_j)| = {max(same):.2e}")
    # sum_c m_j q_c over an atom's columns: the projected <J_z>, the moment's proxy.
    mj = np.array([c.mj for c in channels])
    for atom in atoms:
        mine = np.array([c.atom == atom for c in channels])
        print(f"closed grid: projected <J_z> on atom {atom} = {(mj * q_closed)[mine].sum():+.4f}")
for name, p in rules.items():
    q = charges(p, wedge["wg"])
    print(f"  {name:9s} max|q_wedge - q_closed| = {np.abs(q - q_closed).max():.2e}")
