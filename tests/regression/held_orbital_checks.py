"""The FeO runs of Stage 2 and the numbers its slow tests read (no assertion here).

``notes/spin-orbital/stage2/DESIGN.md`` point 6, checks 6 to 11. :func:`run` makes one
FeO run at 2x2x2, held on the e_g' doublet or free, and returns a plain record; the
``check_*`` functions take records and return the numbers the bounds are on. The same
records are written by ``notes/spin-orbital/stage2/feo_held.py``, which is how the
bounds of ``test_feo_held_orbital.py`` were measured on D22 (``RECORD.md``).

The cell is FeO of the guide (ultrasoft, U = 4.3 eV on Fe 3d, plain mixing at 0.3),
under ``nosym`` unless the group route is asked for. The seed of an angle ``theta`` is
on one sheet: ``cos(b0) u + sin(b0) (cos chi a + sin chi b)``, ``u`` the a1g vector of
the cubic basis, ``b0 = 64`` degrees and ``chi`` the one of ``theta/2``,
``theta/2 + 180`` nearest to 0, 120 or 240 degrees.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PSEUDO = ROOT / "tests" / "data" / "pseudo"
BOHR = 0.529177210903
CUBIC = np.diag([1.0, 0.0, 0.0, 1.0, 0.0])
FE = (2, 3)
T2G, A1G = 0, 2
BETA0 = np.radians(64.0)


def feo(kmesh=2, nosym=True):
    from defuqumat import Calculator
    from defuqumat.units import RY_TO_EV

    a = 8.19 * BOHR
    system = {"starting_magnetization(1)": 0.0, "starting_magnetization(2)": 0.5,
              "starting_magnetization(3)": -0.5,
              "hubbard_occ(2,1)": 6.0, "hubbard_occ(3,1)": 6.0}
    if nosym:
        system["nosym"] = True
    return Calculator.from_keywords(
        lattice=a * np.array([[0.5, 0.5, 1.0], [0.5, 1.0, 0.5], [1.0, 0.5, 0.5]]),
        atoms=[("O", (0.25, 0.25, 0.25)), ("O", (0.75, 0.75, 0.75)),
               ("Fe1", (0, 0, 0)), ("Fe2", (0.5, 0.5, 0.5))],
        pseudos={"O": "O.pz-rrkjus.UPF", "Fe1": "Fe.pz-nd-rrkjus.UPF",
                 "Fe2": "Fe.pz-nd-rrkjus.UPF"}, pseudo_dir=str(PSEUDO),
        ecut=30.0 * RY_TO_EV, ecutrho=240.0 * RY_TO_EV, kmesh=(kmesh,) * 3, nbands=20,
        smearing=0.01 * RY_TO_EV, spin="collinear",
        hubbard={"U": {"Fe1-3d": 4.3, "Fe2-3d": 4.3}},
        qe={"system": system,
            "electrons": {"mixing_mode": "plain", "mixing_beta": 0.3, "conv_thr": 1e-9}})


def basis_of(calc):
    from defuqumat.hubbard.orbitals import OrbitalBasis

    return OrbitalBasis.from_calculation(calc, reference={a: CUBIC for a in FE})


def seed_vector(basis, atom, theta_deg):
    from defuqumat.hubbard.orbitals import doublet_seed

    theta = float(theta_deg) % 360.0
    if min(abs(theta - r) for r in (60.0, 180.0, 300.0)) < 1e-9:
        return np.real(doublet_seed(basis, atom, T2G, np.radians(theta)))
    half = theta / 2.0
    chi = min((half, half + 180.0),
              key=lambda c: min(abs((c % 360.0) - d) for d in (0.0, 120.0, 240.0, 360.0)))
    u = basis.vectors[atom][A1G][:, 0]
    a, b = basis.doublet_vectors(atom, T2G).T
    c = np.radians(chi)
    return np.cos(BETA0) * u + np.sin(BETA0) * (np.cos(c) * a + np.sin(c) * b)


def seed_ns(calculation, basis, angles):
    from defuqumat.hubbard.occupations import seed_occupations
    from defuqumat.hubbard.orbitals import complete_orbitals

    seeds = {atom: (np.ones(5), [1.0, 0.0, 0.0, 0.0, 0.0],
                    complete_orbitals(seed_vector(basis, atom, angle)))
             for atom, angle in zip(FE, angles)}
    return np.asarray(seed_occupations(calculation, seeds))


def sheet(ns, setup, basis):
    """Per iron (string key): the minority tau and chi_m, the angle of the a1g-doublet block."""
    out = {}
    ns = np.asarray(ns)
    for slot, atom in enumerate(setup.atoms):
        minority = 1 if np.trace(ns[0, slot]) >= np.trace(ns[1, slot]) else 0
        n = ns[minority, slot, :5, :5]
        u = basis.vectors[int(atom)][A1G][:, 0]
        a, b = basis.doublet_vectors(int(atom), T2G).T
        tau = (float(a @ n @ a - b @ n @ b), float(a @ n @ b + b @ n @ a))
        m = (float(u @ n @ a), float(u @ n @ b))
        out[str(int(atom))] = {
            "tau": tau, "theta_deg": float(np.degrees(np.arctan2(tau[1], tau[0]))),
            "chi_m_deg": float(np.degrees(np.arctan2(m[1], m[0])) % 360.0)}
    return out


def record(calc, result, basis, **extra):
    rec = {
        "energy_Ry": float(result.total_energy),
        "iterations": int(result.iterations),
        "converged": bool(result.converged),
        "ns_penalty_energy": result.ns_penalty_energy,
        "constraints": [dict(r.__dict__) for r in result.orbital_constraints],
        "sheet": sheet(result.ns, calc.calculation.hubbard, basis),
        "ns_distance_from_start": result.ns_distance_from_start,
    }
    rec.update(extra)
    return rec


def run(targets=(30.0, 30.0), lam=1.0, free=False, group=False, frozen=False,
        release=False, conv_thr=1e-11, kmesh=2):
    """One FeO run seeded at ``targets`` (degrees per iron), held at ``lam`` Ry unless ``free``."""
    parent = feo(kmesh=kmesh, nosym=not group)
    basis = basis_of(parent)
    if group:
        parent = parent.with_seed_group(seed_ns(parent.calculation, basis, targets))
    calc = parent if free else parent.with_orbital_constraint(
        basis, {a: (T2G, np.radians(t)) for a, t in zip(FE, targets)}, penalty=lam)
    result = calc.get_scf(starting_ns=seed_ns(calc.calculation, basis, targets),
                          conv_thr=conv_thr, max_iterations=300)
    rec = record(calc, result, basis, lam=None if free else lam,
                 nsym=int(calc.calculation.symmetries.nsym) if calc.calculation.use_symmetry else 1)
    if frozen:
        from defuqumat.forces.energy import frozen_energy, state_from_result

        bare = calc.calculation if free else calc.without_orbital_constraints().calculation
        rec["frozen_minus_total_Ry"] = float(frozen_energy(
            bare, bare.system.structure.positions, state_from_result(result))) - rec["energy_Ry"]
    if release:
        free_calc = calc.without_orbital_constraints()
        released = free_calc.get_scf(conv_thr=conv_thr, max_iterations=300)
        rec["release"] = record(free_calc, released, basis)
    return rec


# ----------------------------------------------------------------------------
# the numbers


def _by_atom(rec):
    return {int(r["atom"]): r for r in rec["constraints"]}


def pair(r1, r2):
    """``(dE, sum (g1+g2)/2 . dtau, the same with the target step, reversed)`` in Ry."""
    d_e = r2["energy_Ry"] - r1["energy_Ry"]
    c1, c2 = _by_atom(r1), _by_atom(r2)
    measured = targets = 0.0
    for atom in c1:
        g1, g2 = np.array(c1[atom]["gradient"]), np.array(c2[atom]["gradient"])
        measured += 0.5 * (g1 + g2) @ (np.array(c2[atom]["tau"]) - np.array(c1[atom]["tau"]))
        targets += 0.5 * (c1[atom]["slope_theta"] + c2[atom]["slope_theta"]) * (
            c2[atom]["theta_target"] - c1[atom]["theta_target"])
    return d_e, measured, targets, -measured


def check_moves(free, held):
    """Check 6: where the free run went, where the held one stayed, and the release."""
    theta_free = max(abs(s["theta_deg"]) for s in free["sheet"].values())
    out = {
        "theta_free_deg": theta_free,
        "miss_held_deg": max(abs(np.degrees(r["theta"] - r["theta_target"]))
                             for r in held["constraints"]),
        "verdicts": [r["verdict"] for r in held["constraints"]],
        "penalty": held["ns_penalty_energy"],
        "above_free_Ry": held["energy_Ry"] - free["energy_Ry"],
        "same_sheet": all(abs(s["chi_m_deg"] - s["theta_deg"] / 2.0) < 5.0
                          for s in held["sheet"].values()),
    }
    release = held.get("release")
    if release is not None:
        out["release_distance"] = min(release["ns_distance_from_start"].values())
        out["release_theta_deg"] = max(abs(s["theta_deg"]) for s in release["sheet"].values())
        out["release_minus_free_Ry"] = release["energy_Ry"] - free["energy_Ry"]
    return out


def check_chain(chain):
    """Checks 7 to 9: the ratio of the measured-tau sum to dE for each neighbouring pair."""
    out = []
    for r1, r2 in zip(chain, chain[1:]):
        d_e, measured, targets, reversed_ = pair(r1, r2)
        out.append({"dE": d_e, "ratio": measured / d_e, "target_ratio": targets / d_e,
                    "reversed_ratio": reversed_ / d_e})
    return out


def check_lambda(runs):
    """Check 8: ``lambda tau_perp`` per run and the miss in degrees."""
    out = []
    for rec in runs:
        c = rec["constraints"]
        out.append({"lam": rec["lam"],
                    "lam_tau_perp": [r["penalty"] * r["tau_perp"] for r in c],
                    "miss_deg": [np.degrees(r["theta"] - r["theta_target"]) for r in c],
                    "iterations": rec["iterations"]})
    return out


def check_same_state(r1, r2, turn_deg=0.0):
    """Check 11: two runs of one held state (or of its image turned by ``turn_deg``).

    ``(dE, residual)``: the energy difference and what is left of it after the first-order
    term ``sum (g1+g2)/2 . dtau``, with the tau of the second run turned back. A held total
    is stationary for E plus the penalty and not for E, so it moves at first order in
    tau_perp, by lambda tau_perp times its noise (4e-7 to 1e-6 at conv_thr = 1e-11, against
    1.7e-5 along the target, which is radial and free), where a free total moves at second
    order.
    """
    turn = np.radians(-turn_deg)
    rotation = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    d_e = r2["energy_Ry"] - r1["energy_Ry"]
    first = 0.0
    for a, b in zip(r1["constraints"], r2["constraints"]):
        tau_b, g_b = rotation @ np.array(b["tau"]), rotation @ np.array(b["gradient"])
        first += 0.5 * (np.array(a["gradient"]) + g_b) @ (tau_b - np.array(a["tau"]))
    return d_e, d_e - first
