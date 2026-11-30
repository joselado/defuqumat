"""Reference implementation of the doublet rules of CONVENTIONS.md, for the checks only.

Nothing here is the package's code. It is the numerical statement of the two rules that
check2 compares: the rule of the plan ("plan") and the rule of the specification ("spec").
Site groups with a threefold axis only (C3v, D3d): the character of E is read from the
trace of the proper part of the rotation.
"""
import numpy as np
import jax.numpy as jnp

from defuqumat.paw.symmetry import harmonic_rotations
from defuqumat.pseudo.harmonics import real_spherical_harmonics
from defuqumat.system.symmetry import atom_mapping, cartesian_rotations

TOL = 1e-8


def group_tables(system, group=None, l=2):
    group = system.symmetry_group() if group is None else group
    rot = np.asarray(cartesian_rotations(system.cell, group))
    d = np.asarray(harmonic_rotations(system.cell, group, l)[l])
    mapping = np.asarray(atom_mapping(system.cell, system.structure, group))
    return group, rot, d, mapping


def harmonics(vectors, l=2):
    return np.asarray(real_spherical_harmonics(jnp.asarray(vectors), l))[..., l * l:(l + 1) ** 2]


def axis_angle(rotation):
    """(n, phi) of the proper part: counterclockwise by phi in [0, pi] about n."""
    proper = rotation * np.sign(np.linalg.det(rotation))
    cosine = np.clip((np.trace(proper) - 1) / 2, -1, 1)
    phi = float(np.arccos(cosine))
    if abs(phi) < 1e-6:
        return np.zeros(3), 0.0
    if abs(phi - np.pi) < 1e-6:
        m = 0.5 * (proper + np.eye(3))                 # n n^T
        n = m[:, np.argmax(np.diag(m))]
        n = n / np.linalg.norm(n)
        return sign_normalised(n), np.pi
    v = np.array([proper[2, 1] - proper[1, 2], proper[0, 2] - proper[2, 0], proper[1, 0] - proper[0, 1]])
    return v / np.linalg.norm(v), phi


def sign_normalised(n):
    first = next(i for i in range(3) if abs(n[i]) > 1e-6)
    return n if n[first] > 0 else -n


def chi_e(rotation):
    t = round(float(np.trace(rotation * np.sign(np.linalg.det(rotation)))))
    return {3: 2.0, 0: -1.0, -1: 0.0}[t]


def isotypic_e(dsite, rsite, chi=chi_e):
    """Projector on the E part of the shell, by the characters."""
    return sum(chi(r) * d for r, d in zip(rsite, dsite)) * 2.0 / len(dsite)


def projector_range(p):
    values, vectors = np.linalg.eigh(0.5 * (p + p.T))
    return vectors[:, values > 0.5]


def doublets(dsite, rsite, reference, gap=1e-3, chi=chi_e):
    """Projectors on the copies of E, ordered by the eigenvalue of the reference (ascending)."""
    q = projector_range(isotypic_e(dsite, rsite, chi))
    assert q.shape[1] in (2, 4), q.shape
    if q.shape[1] == 2:
        return [(np.nan, q @ q.T)]
    values, u = np.linalg.eigh(q.T @ reference @ q)
    assert abs(values[1] - values[0]) < 1e-8 and abs(values[3] - values[2]) < 1e-8, values
    if values[2] - values[1] < gap:
        raise ValueError(f"the two copies are closer than the gap: {values}")
    out = []
    for pair in ((0, 1), (2, 3)):
        v = q @ u[:, pair]
        out.append((float(values[pair[0]]), v @ v.T))
    return out


def block(p, d):
    v = projector_range(p)
    return v.T @ d @ v


def reflections(dsite, projectors):
    """Site operations that act as a reflection (det -1) on every doublet."""
    return [s for s, d in enumerate(dsite)
            if all(abs(np.linalg.det(block(p, d)) + 1) < 1e-6 for p in projectors)]


def turns(dsite, projectors):
    """Site operations that turn every doublet by an angle that is not 0 or pi."""
    out = []
    for s, d in enumerate(dsite):
        blocks = [block(p, d) for p in projectors]
        if all(abs(np.linalg.det(b) - 1) < 1e-6 and abs(np.trace(b)) < 2 - 1e-6 for b in blocks):
            out.append(s)
    return out


def named_reflection(dsite, rsite, projectors):
    """The reflection of the specification: twofold proper part first, then the axis with
    the smallest (|n_z|, |n_x|), then the largest sign-normalised axis, then the proper one."""
    keys = []
    for s in reflections(dsite, projectors):
        n, phi = axis_angle(rsite[s])
        n = sign_normalised(n)
        keys.append((0 if abs(phi - np.pi) < 1e-6 else 1,
                     round(abs(n[2]), 6), round(abs(n[0]), 6),
                     tuple(-np.round(n, 6)), 0 if np.linalg.det(rsite[s]) > 0 else 1, s))
    return min(keys)[-1]


def named_turn(dsite, rsite, projectors):
    """The turn of the specification: counterclockwise about a sign-normalised axis, the
    smallest angle, then the largest axis, then the proper one."""
    keys = []
    for s in turns(dsite, projectors):
        n, phi = axis_angle(rsite[s])
        if np.abs(sign_normalised(n) - n).max() > 1e-6:
            continue                                   # this is the inverse of a kept one
        keys.append((round(phi, 6), tuple(-np.round(n, 6)),
                     0 if np.linalg.det(rsite[s]) > 0 else 1, s))
    return min(keys)[-1]


def first_vector(p, dsigma=None):
    """+1 eigenvector of the reflection in the doublet; with no reflection, the projection
    of the first real harmonic that has one (norm above 1e-6)."""
    if dsigma is None:
        a = p[:, np.flatnonzero(np.linalg.norm(p, axis=0) > 1e-6)[0]]
    else:
        q = 0.5 * p @ (np.eye(len(p)) + dsigma)
        a = q[:, np.argmax(np.linalg.norm(q, axis=0))]
    a = a / np.linalg.norm(a)
    top = np.flatnonzero(np.abs(a) >= np.abs(a).max() - TOL)[0]
    return a if a[top] > 0 else -a


def second_vector_plan(p, dsigma):
    q = 0.5 * p @ (np.eye(len(p)) - dsigma)
    b = q[:, np.argmax(np.linalg.norm(q, axis=0))]
    b = b / np.linalg.norm(b)
    first = np.flatnonzero(np.abs(b) > TOL)[0]
    return b if b[first] > 0 else -b


def second_vector_spec(a, dturn):
    b = dturn @ a - (a @ dturn @ a) * a
    return b / np.linalg.norm(b)


def basis(dsite, rsite, reference, rule, sigma=None, gap=1e-3, chi=chi_e):
    """[(eigenvalue, B (ldim, 2))] per copy, and the operations used (site indices)."""
    copies = doublets(dsite, rsite, reference, gap, chi)
    projectors = [p for _, p in copies]
    if sigma is None and reflections(dsite, projectors):
        sigma = named_reflection(dsite, rsite, projectors) if rule == "spec" else reflections(dsite, projectors)[0]
    turn = named_turn(dsite, rsite, projectors)
    out = []
    for value, p in copies:
        a = first_vector(p, None if sigma is None else dsite[sigma])
        b = second_vector_plan(p, dsite[sigma]) if rule == "plan" else second_vector_spec(a, dsite[turn])
        out.append((value, np.stack([a, b], axis=1)))
    return out, sigma, turn


def tau_from_ns(ns2):
    """(tau^x, tau^y, tau^z) from the 2x2 block B^T ns B in the code's layout (rho^T)."""
    return np.array([2 * ns2[0, 1].real, 2 * ns2[0, 1].imag, (ns2[0, 0] - ns2[1, 1]).real])


def tau_law(o, time_reversed=False):
    """3x3 matrix acting on (tau^x, tau^y, tau^z) for the doublet matrix O_g."""
    sx = np.array([[0, 1], [1, 0]], float)
    sz = np.array([[1, 0], [0, -1]], float)
    m = np.zeros((3, 3))
    for i, si in ((0, sx), (2, sz)):
        for j, sj in ((0, sx), (2, sz)):
            m[i, j] = 0.5 * np.trace(si @ o @ sj @ o.T)
    m[1, 1] = np.linalg.det(o) * (-1.0 if time_reversed else 1.0)
    return m


def turn_of_theta(o):
    """(det, 2 alpha in degrees): theta' = theta + 2 alpha (det +1), theta' = 2 alpha - theta (det -1)."""
    return int(round(np.linalg.det(o))), round(float(np.degrees(2 * np.arctan2(o[1, 0], o[0, 0]))) % 360.0, 6) % 360.0


def neighbour_tensor(system, atom, width=0.6, cutoff=3.0, l=2):
    """sum over the neighbours of Y(d) Y(d)^T exp(-(d / width alat)^2): a geometric reference."""
    at = np.asarray(system.cell.at)
    alat = float(system.cell.alat)
    pos = np.asarray(system.structure.positions)
    shifts = np.array([[i, j, k] for i in range(-4, 5) for j in range(-4, 5) for k in range(-4, 5)]) @ at
    total = np.zeros((2 * l + 1, 2 * l + 1))
    for other in range(len(pos)):
        d = pos[other] + shifts - pos[atom]
        r = np.linalg.norm(d, axis=1)
        keep = (r > 1e-6) & (r < cutoff * alat)
        y = harmonics(d[keep], l)
        total += np.einsum("d,da,db->ab", np.exp(-(r[keep] / (width * alat)) ** 2), y, y)
    return total


def doublet_angle(o):
    """alpha in degrees, in (-180, 180]: the first column of O is (cos alpha, sin alpha)."""
    return round(float(np.degrees(np.arctan2(o[1, 0], o[0, 0]))), 6)
