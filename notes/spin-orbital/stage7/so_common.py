"""Shared pieces of Stage 7a: FeO in a spinor run with spin-orbit coupling and a U.

The cell, the U and the mixing are those of the Stage 1.0 record
(``notes/spin-orbital/stage1/feo_common.py``); the datasets are the fully
relativistic ultrasoft ones already in ``tests/data/pseudo`` (PBE), so the
functional is PBE where Stage 1 was LDA, and nothing here is compared with a
Stage 1 energy.

The seeds, the orbital basis (the cubic eg projector as the reference, one
basis for every state of the cell) and the read-out of a result:
per Fe the spin and orbital moment of the shell from ``ns``, ``<L.S>``, the
pseudospin of the t2g-derived doublet in the minority channel along the atom's
own axis, the count gap and ``ns_distance_from_start``.
"""
import json
import os

import numpy as np

import defuqumat
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
PSEUDO = os.path.join(ROOT, "tests", "data", "pseudo")
BOHR = 0.529177210903
A = 8.19 * BOHR
FE = (2, 3)                      # the two iron atoms (from 0)
NELEC = 44                       # 2 x 16 (Fe, 3s3p3d4s) + 2 x 6 (O)

print("defuqumat from", defuqumat.__file__, flush=True)

AXES = {
    "111": np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0),
    "1-10": np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0),
}


def feo_soc(kmesh=(2, 2, 2), axis="111", moment=4.0, ecut_ry=30.0, ecutrho_ry=240.0,
            nbands=56, conv_thr=1e-9, beta=0.3):
    """Antiferromagnetic FeO, spinor, spin-orbit coupling, U = 4.3 eV on Fe 3d, nosym.

    Fe1 carries ``+moment * n`` and Fe2 ``-moment * n`` (Bohr magnetons, a
    starting value) with ``n`` the unit vector of ``axis``.
    """
    n = AXES[axis]
    return Calculator.from_keywords(
        lattice=A * np.array([[0.5, 0.5, 1.0], [0.5, 1.0, 0.5], [1.0, 0.5, 0.5]]),
        atoms=[("O", (0.25, 0.25, 0.25), (0.0, 0.0, 0.0)),
               ("O", (0.75, 0.75, 0.75), (0.0, 0.0, 0.0)),
               ("Fe1", (0, 0, 0), tuple(moment * n)),
               ("Fe2", (0.5, 0.5, 0.5), tuple(-moment * n))],
        pseudos={"O": "O.rel-pbe-n-rrkjus_psl.1.0.0.UPF",
                 "Fe1": "Fe.rel-pbe-spn-rrkjus_psl.0.2.1.UPF",
                 "Fe2": "Fe.rel-pbe-spn-rrkjus_psl.0.2.1.UPF"}, pseudo_dir=PSEUDO,
        ecut=ecut_ry * RY_TO_EV, ecutrho=ecutrho_ry * RY_TO_EV, kmesh=kmesh,
        nbands=nbands, smearing=0.01 * RY_TO_EV, spin="noncollinear", spin_orbit=True,
        hubbard={"U": {"Fe1-3d": 4.3, "Fe2-3d": 4.3}},
        qe={"system": {"nosym": True, "hubbard_occ(2,1)": 6.0, "hubbard_occ(3,1)": 6.0},
            "electrons": {"mixing_mode": "plain", "mixing_beta": beta,
                          "conv_thr": conv_thr}})


# ---------------------------------------------------------------------------
# the basis and the seeds
# ---------------------------------------------------------------------------

EG_REFERENCE = np.diag([1.0, 0, 0, 1.0, 0])       # projector on 3z2-r2 and x2-y2


def orbital_basis(calc):
    """One basis for every state of the cell: the cubic eg projector as reference.

    Doublet 0 is then the t2g-derived e_g' pair and multiplet 2 the a1g singlet
    (Stage 1, CODE.md).
    """
    from defuqumat.hubbard.orbitals import OrbitalBasis
    return OrbitalBasis.from_calculation(calc, reference={a: EG_REFERENCE for a in FE})


def angular_matrices():
    from defuqumat.projwfc.angular_momentum import orbital_matrices
    return np.asarray(orbital_matrices(2))       # (3, 5, 5) on the code's harmonics


def shell_moments(ns, setup):
    """Per Fe: <L>, <S> = <sigma>/2, <L.S> of the 3d shell, from a packed spinor ns.

    ``total = (Tr_s rho)^T`` and ``m_a = (Tr_s sigma_a rho)^T`` (CONVENTIONS.md
    (i)), so ``Tr(rho_orb L_a) = sum_{ij} total_ij (L_a)_ij`` elementwise, and
    ``<L.S> = (1/2) sum_a sum_ij m_a,ij (L_a)_ij``. The operator is ``L`` of the
    real harmonics (``orbital_matrices(2)``) acting in the span of the Hubbard
    projectors (``Hubbard_projectors = 'atomic'``), in units of hbar.
    """
    from defuqumat.hubbard.occupations import spinor_ns_components
    total, m = (np.asarray(x) for x in spinor_ns_components(np.asarray(ns)))
    lmat = angular_matrices()
    out = {}
    for slot, atom in enumerate(setup.atoms):
        t = total[slot, :5, :5]
        mm = m[:, slot, :5, :5]
        lvec = np.array([np.sum(t * lmat[a]) for a in range(3)])
        svec = 0.5 * np.array([np.trace(mm[a]) for a in range(3)])
        ls = 0.5 * sum(np.sum(mm[a] * lmat[a]) for a in range(3))
        out[int(atom)] = {
            "L": [float(np.real(x)) for x in lvec],
            "L_imag_max": float(np.abs(np.imag(lvec)).max()),
            "S": [float(np.real(x)) for x in svec],
            "LdotS": float(np.real(ls)),
            "n_d": float(np.real(np.trace(t))),
        }
    return out


def minority_seed(calc, vectors):
    """A starting ns: majority 3d full, one minority electron in ``vectors[atom]``.

    Built by ``seed_occupations`` with ``complete_orbitals`` of the vector, on
    each Fe along the atom's own spin axis read from ``starting_ns()``.
    """
    from defuqumat.hubbard import seed_occupations
    from defuqumat.hubbard.orbitals import complete_orbitals
    return np.asarray(seed_occupations(calc.calculation, {
        atom: (np.ones(5), [1.0, 0, 0, 0, 0], complete_orbitals(vectors[atom]))
        for atom in FE}))


def seed_vectors(basis, kind, axis_by_atom=None, sign_by_atom=None):
    """The minority orbital of each Fe for a seed kind.

    ``a1g``: the singlet; ``egp``: the real ``a`` of the e_g' doublet
    (``doublet_seed(theta=0)``); ``cplx``: ``doublet_seed(theta=pi/2,
    phi=sign*pi/2)``, ``tau^y = sign``, one sign per atom.
    """
    from defuqumat.hubbard.orbitals import doublet_seed
    out = {}
    for atom in FE:
        if kind == "a1g":
            out[atom] = np.asarray(basis.vectors[atom][2][:, 0], float)
        elif kind == "egp":
            out[atom] = np.real(doublet_seed(basis, atom, 0, 0.0))
        elif kind == "cplx":
            s = sign_by_atom[atom]
            out[atom] = doublet_seed(basis, atom, 0, np.pi / 2, s * np.pi / 2)
        else:
            raise ValueError(kind)
    return out


def atom_axes(calc):
    """Unit spin axis of each Fe from the trace of the Pauli vector of starting_ns()."""
    from defuqumat.hubbard.occupations import spinor_ns_components
    setup = calc.calculation.hubbard
    _, m = (np.asarray(x) for x in spinor_ns_components(np.asarray(calc.calculation.starting_ns())))
    out = {}
    for slot, atom in enumerate(setup.atoms):
        v = np.real(np.trace(m[:, slot], axis1=-2, axis2=-1))
        out[int(atom)] = v / np.linalg.norm(v)
    return out


# ---------------------------------------------------------------------------
# reading a result
# ---------------------------------------------------------------------------

def count_gap(result, nelec=NELEC):
    e = np.asarray(result.eigenvalues) * RY_TO_EV          # (nk, nbnd), spinor
    return {"gap_eV": float(e[:, nelec].min() - e[:, nelec - 1].max()),
            "vbm_eV": float(e[:, nelec - 1].max()), "cbm_eV": float(e[:, nelec].min()),
            "fermi_eV": float(result.fermi_energy) * RY_TO_EV}


def read_result(calc, result, basis, axes_by_atom):
    setup = result.hubbard_setup
    ns = np.asarray(result.ns)
    mom = shell_moments(ns, setup)
    order = result.orbital_order(basis)
    tm = result.tensor_moments
    eig = {int(a): np.asarray(v).tolist() for a, v in result.hubbard_eigenvalues.items()}
    out = {"energy_Ry": float(result.total_energy), "iterations": int(result.iterations),
           "converged": bool(result.converged), "accuracy": float(result.accuracy),
           "nk": int(np.asarray(result.eigenvalues).shape[0]),
           "gap": count_gap(result),
           "ns_distance_from_start": {int(k): float(v) for k, v in
                                      (result.ns_distance_from_start or {}).items()},
           "atoms": {}}
    for atom in FE:
        n = np.asarray(axes_by_atom[atom])
        rec = dict(mom[atom])
        rec["L_along_own_axis"] = float(np.dot(rec["L"], n))
        rec["S_along_own_axis"] = float(np.dot(rec["S"], n))
        rec["L_along_111"] = float(np.dot(rec["L"], AXES["111"]))
        # w(1 0 1)_0 against <L_z> = -sqrt(20) w(1 0 1)_0 (another code path)
        w = None
        for label, value in tm.get(atom, {}).items():
            if tuple(label) == (1, 0, 1, 0):
                w = complex(value)
        rec["Lz_from_tensor_moment"] = None if w is None else float(-np.sqrt(20.0) * w.real)
        ch = order[atom]
        rec["axis"] = list(ch["minority"].axis)
        for name in ("majority", "minority"):
            c = ch[name]
            rec[name] = {"fillings": [float(x) for x in c.fillings],
                         "tau_egp": list(c.tau[0]),
                         "theta_egp": c.theta[0],
                         "a1g_egp_block": np.real(np.asarray(c.blocks[(0, 2)])).tolist()
                         if (0, 2) in c.blocks else None}
        rec["ns_eigenvalues"] = eig[atom]
        out["atoms"][atom] = rec
    return out


def save_json(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
