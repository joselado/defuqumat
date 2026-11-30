"""Shared pieces of the Stage 1.0 harness: the FeO cell under nosym, the trigonal
orbitals from the site D matrices, the seeds, and the analysis of a result."""
import json
import os
import sys

import numpy as np

import defuqumat
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
PSEUDO = os.path.join(ROOT, "tests", "data", "pseudo")
BOHR = 0.529177210903
A = 8.19 * BOHR

print("defuqumat from", defuqumat.__file__, flush=True)


def feo(kmesh=(2, 2, 2), nosym=True):
    """Antiferromagnetic FeO of the guide, U = 4.3 eV on Fe 3d, optionally nosym."""
    system = {"starting_magnetization(1)": 0.0, "starting_magnetization(2)": 0.5,
              "starting_magnetization(3)": -0.5,
              "hubbard_occ(2,1)": 6.0, "hubbard_occ(3,1)": 6.0}
    if nosym:
        system["nosym"] = True
    return Calculator.from_keywords(
        lattice=A * np.array([[0.5, 0.5, 1.0], [0.5, 1.0, 0.5], [1.0, 0.5, 0.5]]),
        atoms=[("O", (0.25, 0.25, 0.25)), ("O", (0.75, 0.75, 0.75)),
               ("Fe1", (0, 0, 0)), ("Fe2", (0.5, 0.5, 0.5))],
        pseudos={"O": "O.pz-rrkjus.UPF", "Fe1": "Fe.pz-nd-rrkjus.UPF",
                 "Fe2": "Fe.pz-nd-rrkjus.UPF"}, pseudo_dir=PSEUDO,
        ecut=30.0 * RY_TO_EV, ecutrho=240.0 * RY_TO_EV, kmesh=kmesh, nbands=20,
        smearing=0.01 * RY_TO_EV, spin="collinear",
        hubbard={"U": {"Fe1-3d": 4.3, "Fe2-3d": 4.3}},
        qe={"system": system,
            "electrons": {"mixing_mode": "plain", "mixing_beta": 0.3, "conv_thr": 1e-9}})


# ---------------------------------------------------------------------------
# the orbitals
# ---------------------------------------------------------------------------

def harmonic_polynomials():
    """Express the code's five l=2 real harmonics in the cubic polynomials.

    Returns (C, names): Y_m = sum_p C[m, p] P_p / |r|^2 with P = xy, yz, zx,
    x2-y2, 3z2-r2 (each normalised so that its own norm on the sphere is one).
    """
    import jax.numpy as jnp
    from defuqumat.pseudo.harmonics import real_spherical_harmonics

    rng = np.random.default_rng(0)
    v = rng.normal(size=(400, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    y = np.asarray(real_spherical_harmonics(jnp.asarray(v), 2))[:, 4:9]
    x, yy, z = v.T
    c = np.sqrt(15.0 / (4 * np.pi))
    p = np.stack([c * x * yy, c * yy * z, c * z * x, c / 2 * (x * x - yy * yy),
                  np.sqrt(5 / (16 * np.pi)) * (3 * z * z - 1)], axis=1)
    coef, *_ = np.linalg.lstsq(p, y, rcond=None)   # y = p @ coef
    fit = np.abs(p @ coef - y).max()
    return coef.T, fit, ["xy", "yz", "zx", "x2-y2", "3z2-r2"]


def site_operations(calc, atom):
    """Indices of the full-group operations that send ``atom`` to itself."""
    from defuqumat.system.symmetry import atom_mapping
    calculation = calc.calculation
    system = calculation.system
    sym = calculation.symmetries
    mapping = atom_mapping(system.cell, system.structure, sym)
    return [s for s in range(sym.nsym) if int(mapping[s, atom]) == atom]


def d_matrices(calc):
    from defuqumat.paw.symmetry import harmonic_rotations
    from defuqumat.system.symmetry import cartesian_rotations
    calculation = calc.calculation
    d = harmonic_rotations(calculation.system.cell, calculation.symmetries, 2)[2]
    r = cartesian_rotations(calculation.system.cell, calculation.symmetries)
    return np.asarray(d), np.asarray(r)


def unitary_from(v):
    """A real orthogonal 5x5 matrix whose first column is ``v``."""
    v = np.asarray(v, float) / np.linalg.norm(v)
    q, _ = np.linalg.qr(np.column_stack([v, np.eye(5)]))
    q = q[:, :5]
    if q[:, 0] @ v < 0:
        q[:, 0] *= -1
    return q


def seed_ns(calc, orbital):
    """Starting ns: majority full, one minority electron in ``orbital`` (5-vector
    in the code's real harmonics), on both Fe atoms, each along its own axis.

    Built as the task says: seed_occupations' diagonal matrix with the minority
    electron in harmonic 0, then the minority block turned by the orthogonal U
    whose first column is ``orbital``: n -> U n U^T.
    """
    from defuqumat.hubbard.occupations import seed_occupations
    setup = calc.calculation.hubbard
    seeds = {atom: (np.ones(5), np.array([1.0, 0, 0, 0, 0])) for atom in setup.atoms}
    ns = np.array(seed_occupations(calc.calculation, seeds))
    u = unitary_from(orbital)
    for slot in range(setup.nslot):
        up = np.trace(ns[0, slot]) >= np.trace(ns[1, slot])
        minority = 1 if up else 0
        ns[minority, slot, :5, :5] = u @ ns[minority, slot, :5, :5] @ u.T
    return ns


# ---------------------------------------------------------------------------
# reading a result
# ---------------------------------------------------------------------------

def full_group_symmetrizer(calc):
    from defuqumat.hubbard.occupations import build_ns_symmetry
    c = calc.calculation
    return build_ns_symmetry(c.hubbard, c.system.cell, c.system.structure, c.symmetries)


def group_residual(sym, ns):
    """Per slot, || ns - <ns>_G || (Frobenius over both spins)."""
    ns = np.asarray(ns)
    avg = np.asarray(sym.apply(ns))
    return [float(np.linalg.norm(ns[:, s] - avg[:, s])) for s in range(ns.shape[1])]


def gap_report(result, nelec_per_spin=None):
    """Band edges around the Fermi level, on the k-mesh of the run, in eV."""
    e = np.asarray(result.eigenvalues_by_spin) * RY_TO_EV   # (2, nk, nbnd)
    ef = float(result.fermi_energy) * RY_TO_EV
    below = e[e <= ef]
    above = e[e > ef]
    vbm, cbm = float(below.max()), float(above.min())
    out = {"fermi_eV": ef, "vbm_eV": vbm, "cbm_eV": cbm, "gap_eV": cbm - vbm}
    if nelec_per_spin is not None:
        n = nelec_per_spin
        per = []
        for s in range(e.shape[0]):
            per.append(float(e[s, :, n].min() - e[s, :, n - 1].max()))
        out["count_gap_per_spin_eV"] = per
        out["count_gap_eV"] = float(e[:, :, n].min() - e[:, :, n - 1].max())
    occ = np.asarray(result.occupations)
    occ = occ.reshape(e.shape)
    # f = wg / (the weight of that k): normalise each k row by its largest entry
    f = occ / np.maximum(occ.max(axis=-1, keepdims=True), 1e-300)
    frac = f[(f > 1e-3) & (f < 1 - 1e-3)]
    out["n_fractional_occupations"] = int(np.size(frac))
    out["max_fractional_f"] = float(frac.max()) if frac.size else 0.0
    return out


def trigonal_basis(orbitals):
    """Columns a1g, eg'(+), eg'(-), eg(+), eg(-) in the code's harmonics."""
    return np.column_stack([orbitals["a1g"], orbitals["egp"], orbitals["egp_b"],
                            orbitals["eg"], orbitals["eg_b"]])


def minority_channel(ns, slot):
    return 1 if np.trace(ns[0, slot]) >= np.trace(ns[1, slot]) else 0


def trigonal_report(ns, orbitals, seed_vector=None):
    """Per slot: minority block in the trigonal basis, the blocks that matter,
    the top minority natural orbital and its overlap with the seed vector."""
    T = trigonal_basis(orbitals)
    out = []
    for slot in range(ns.shape[1]):
        m = minority_channel(ns, slot)
        block = T.T @ ns[m, slot, :5, :5] @ T
        w, v = np.linalg.eigh(0.5 * (ns[m, slot, :5, :5] + ns[m, slot, :5, :5].T))
        top = v[:, -1]
        rec = {
            "slot": slot, "minority_channel": m,
            "minority_trigonal": block.tolist(),
            "a1g_occ": float(block[0, 0]),
            "egp_pair_trace": float(block[1, 1] + block[2, 2]),
            "eg_pair_trace": float(block[3, 3] + block[4, 4]),
            "norm_block_egp_eg": float(np.linalg.norm(block[1:3, 3:5])),
            "norm_block_a1g_E": float(np.linalg.norm(block[0, 1:5])),
            "top_minority_eig": float(w[-1]),
            "top_minority_in_trigonal": (T.T @ top).tolist(),
        }
        if seed_vector is not None:
            rec["overlap_top_with_seed"] = float(abs(top @ seed_vector))
        out.append(rec)
    return out


def summary(calc, result, sym, seed=None, label="", orbitals=None, seed_vector=None):
    ns = np.asarray(result.ns)
    setup = calc.calculation.hubbard
    eig = {int(a): np.asarray(v).tolist() for a, v in result.hubbard_eigenvalues.items()}
    out = {
        "label": label,
        "energy_Ry": float(result.total_energy),
        "iterations": int(result.iterations),
        "converged": bool(result.converged),
        "ns_eigenvalues": eig,
        "group_residual": group_residual(sym, ns),
        "gap": gap_report(result, nelec_per_spin=int(round(float(calc.calculation.nelec))) // 2),
        "atoms": list(map(int, setup.atoms)),
    }
    nelec = float(calc.calculation.nelec)
    out["nelec"] = nelec
    out["nk"] = int(np.asarray(result.eigenvalues_by_spin).shape[1])
    if orbitals is not None:
        out["trigonal"] = trigonal_report(ns, orbitals, seed_vector)
    if seed is not None:
        out["dist_from_seed"] = [float(np.linalg.norm(ns[:, s] - seed[:, s]))
                                 for s in range(ns.shape[1])]
    return out


def save_json(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1)


def save_npz(path, calc, result, seed=None):
    ks = calc.calculation.system.kpoints
    np.savez(path, ns=np.asarray(result.ns),
             eigenvalues=np.asarray(result.eigenvalues_by_spin),
             occupations=np.asarray(result.occupations),
             kcoords=np.asarray(ks.coords), kweights=np.asarray(ks.weights),
             fermi=float(result.fermi_energy), energy=float(result.total_energy),
             seed=np.zeros(0) if seed is None else np.asarray(seed))


def load_orbitals():
    z = np.load(os.path.join(HERE, "orbitals.npz"))
    return {k: z[k] for k in z.files}
