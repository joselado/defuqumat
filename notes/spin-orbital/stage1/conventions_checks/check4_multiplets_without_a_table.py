"""The multiplets of a site from the characters of its own D matrices, with no character table.

The symmetrised class sums K_c = sum_{g in c} (D_g + D_g^T)/2 are scalars on every isotypic
part of the shell. Their joint eigenspaces are the isotypic parts. For a part V of dimension
n, c = (1/|G|) sum_g chi_V(g)^2 counts its commutant: n^2/c = d^2 for m copies of a real
irrep of dimension d (m = n/d), and n^2/c = 2 for m = n/2 copies of a pair of conjugate
one-dimensional irreps (a doublet of a group with no mirror).

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage1/conventions_checks/check4_multiplets_without_a_table.py
"""
import os
import sys

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system

import orbital_rules as R

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]


def classes(rsite):
    """Conjugacy classes of the point operations, by their 3x3 matrices."""
    left = list(range(len(rsite)))
    out = []
    while left:
        g = left[0]
        members = [h for h in left if any(np.abs(k @ rsite[g] @ k.T - rsite[h]).max() < 1e-6 for k in rsite)]
        out.append(members)
        left = [h for h in left if h not in members]
    return out


def multiplets(dsite, rsite):
    cls = classes(rsite)
    central = sum(np.sqrt(PRIMES[i]) * sum(0.5 * (dsite[g] + dsite[g].T) for g in c) / len(c)
                  for i, c in enumerate(cls))
    values, vectors = np.linalg.eigh(central)
    groups, start = [], 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] - values[i - 1] > 1e-8:
            groups.append(vectors[:, start:i])
            start = i
    out = []
    for v in groups:
        n = v.shape[1]
        chi = np.array([np.trace(v.T @ d @ v) for d in dsite])
        c = float(np.sum(chi ** 2) / len(dsite))
        ratio = n * n / c
        if abs(ratio - 2) < 1e-6 and n % 2 == 0:
            kind, d, m = "conjugate pair", 2, n // 2
        else:
            d = int(round(np.sqrt(ratio)))
            kind, m = "real", n // d
        out.append((n, d, m, kind, np.round(chi, 6)))
    return len(cls), out


def site(system, atom, group=None):
    group, rot, D, mapping = R.group_tables(system, group)
    ops = [s for s in range(group.nsym) if mapping[s, atom] == atom]
    return D[ops], rot[ops]


def show(tag, dsite, rsite):
    ncls, parts = multiplets(dsite, rsite)
    print(f"{tag}: {len(dsite)} operations, {ncls} classes")
    for n, d, m, kind, chi in parts:
        print(f"    part of dimension {n}: {m} x (irrep of dimension {d}, {kind})")


feo = build_system(parse_pw_input(open(os.path.join(ROOT, "docs/figures/dft-plus-u_feo/feo.in")).read()))
ds, rs = site(feo, 2)
show("FeO, Fe1 (D3d)", ds, rs)
keep = [i for i in range(len(rs)) if np.linalg.det(rs[i]) > 0 and abs(R.axis_angle(rs[i])[1] - np.pi) > 1e-6]
show("its threefold subgroup (C3)", ds[keep], rs[keep])

TEXT = """&control
 calculation = 'scf'
/
&system
 %s, nat = %d, ntyp = 1, ecutwfc = 20, occupations = 'smearing', degauss = 0.02
/
&electrons
/
ATOMIC_SPECIES
 Fe 55.8 Fe.upf
ATOMIC_POSITIONS {crystal}
%s
K_POINTS automatic
 2 2 2 0 0 0
"""
tet = build_system(parse_pw_input(TEXT % ("ibrav = 6, celldm(1) = 7.0, celldm(3) = 1.3", 1, " Fe 0 0 0")))
show("tetragonal site (D4h)", *site(tet, 0))
cub = build_system(parse_pw_input(TEXT % ("ibrav = 1, celldm(1) = 7.0", 1, " Fe 0 0 0")))
show("cubic site (Oh)", *site(cub, 0))
kag = build_system(parse_pw_input(TEXT % ("ibrav = 4, celldm(1) = 10.0, celldm(3) = 1.6", 3,
                                          " Fe 0.5 0.0 0.0\n Fe 0.0 0.5 0.0\n Fe 0.5 0.5 0.0")))
show("kagome site (D2h)", *site(kag, 0))
four = build_system(parse_pw_input(TEXT % ("ibrav = 1, celldm(1) = 10.0", 4,
    " Fe 0.21 0.21 0.21\n Fe 0.21 -0.21 -0.21\n Fe -0.21 0.21 -0.21\n Fe -0.21 -0.21 0.21")))
show("site on a <111> axis (C3v)", *site(four, 1))
