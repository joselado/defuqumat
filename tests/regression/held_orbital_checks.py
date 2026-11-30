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


def feo(kmesh=2, nosym=True, tensor_moments=None, tensor_moment_penalty=None):
    from defuqumat import Calculator
    from defuqumat.units import RY_TO_EV

    a = 8.19 * BOHR
    system = {"starting_magnetization(1)": 0.0, "starting_magnetization(2)": 0.5,
              "starting_magnetization(3)": -0.5,
              "hubbard_occ(2,1)": 6.0, "hubbard_occ(3,1)": 6.0}
    if nosym:
        system["nosym"] = True
    if tensor_moment_penalty is not None:
        system["tensor_moment_penalty"] = float(tensor_moment_penalty)
    return Calculator.from_keywords(
        lattice=a * np.array([[0.5, 0.5, 1.0], [0.5, 1.0, 0.5], [1.0, 0.5, 0.5]]),
        atoms=[("O", (0.25, 0.25, 0.25)), ("O", (0.75, 0.75, 0.75)),
               ("Fe1", (0, 0, 0)), ("Fe2", (0.5, 0.5, 0.5))],
        pseudos={"O": "O.pz-rrkjus.UPF", "Fe1": "Fe.pz-nd-rrkjus.UPF",
                 "Fe2": "Fe.pz-nd-rrkjus.UPF"}, pseudo_dir=str(PSEUDO),
        ecut=30.0 * RY_TO_EV, ecutrho=240.0 * RY_TO_EV, kmesh=(kmesh,) * 3, nbands=20,
        smearing=0.01 * RY_TO_EV, spin="collinear",
        hubbard={"U": {"Fe1-3d": 4.3, "Fe2-3d": 4.3}}, tensor_moments=tensor_moments,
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
        "ns": np.asarray(result.ns).tolist(),
    }
    rec.update(extra)
    return rec


def run(targets=(30.0, 30.0), lam=1.0, free=False, group=False, frozen=False,
        release=False, conv_thr=1e-11, kmesh=2, length=None):
    """One FeO run seeded at ``targets`` (degrees per iron), held at ``lam`` Ry unless ``free``.

    ``length`` adds the row that holds ``|tau|`` too; ``group`` runs under the group
    that keeps the seed (``with_seed_group``) instead of ``nosym``.
    """
    parent = feo(kmesh=kmesh, nosym=not group)
    basis = basis_of(parent)
    if group:
        parent = parent.with_seed_group(seed_ns(parent.calculation, basis, targets))
    calc = parent if free else parent.with_orbital_constraint(
        basis, {a: (T2G, np.radians(t)) for a, t in zip(FE, targets)}, penalty=lam,
        length=length)
    result = calc.get_scf(starting_ns=seed_ns(calc.calculation, basis, targets),
                          conv_thr=conv_thr, max_iterations=300)
    rec = record(calc, result, basis, lam=None if free else lam,
                 nsym=int(calc.calculation.symmetries.nsym) if calc.calculation.use_symmetry else 1,
                 nk=int(len(calc.calculation.system.kpoints.weights)))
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


def run_named_start(targets=(30.0, 30.0), lam=1.0, conv_thr=1e-11):
    """The free run from the seed, then a held calculator derived from it given ``starting_ns``.

    The second ``get_scf`` takes the branch of ``Calculator._seeded`` where a start named
    at the call replaces the inherited state, with its warning, and must land on the run
    held from the same seed on a fresh calculator (``k2_held30_l1``).
    """
    import warnings

    free = feo()
    basis = basis_of(free)
    free.get_scf(starting_ns=seed_ns(free.calculation, basis, targets), conv_thr=conv_thr,
                 max_iterations=300)
    held = free.with_orbital_constraint(
        basis, {a: (T2G, np.radians(t)) for a, t in zip(FE, targets)}, penalty=lam)
    assert held._seed is not None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = held.get_scf(starting_ns=seed_ns(held.calculation, basis, targets),
                              conv_thr=conv_thr, max_iterations=300)
    said = [str(w.message) for w in caught if "inherited" in str(w.message)]
    return record(held, result, basis, lam=lam, warned=said)


def run_card(label=(2, 0, 2, 0), shift=0.3, penalty=20.0, conv_thr=1e-11, reference=None):
    """A collinear TENSOR_MOMENTS row on Fe1, seeded at state (c), its target the free value plus ``shift``.

    ``reference`` is the ``ns`` of the free run from the same seed; its moment, in the
    card's units, is the free value. Returns the free value, the target and the held one.
    """
    from defuqumat.hubbard.ftm import measured_moments

    probe = feo(tensor_moments=[("Fe1-3d", *label, 0.0)])
    free_value = float(measured_moments(np.asarray(reference),
                                        probe.calculation.hubbard.constraints)[0])
    target = free_value + shift
    calc = feo(tensor_moments=[("Fe1-3d", *label, target)], tensor_moment_penalty=penalty)
    basis = basis_of(calc)
    result = calc.get_scf(starting_ns=seed_ns(calc.calculation, basis, (0.0, 0.0)),
                          conv_thr=conv_thr, max_iterations=300)
    held_value = float(measured_moments(np.asarray(result.ns), calc.calculation.hubbard.constraints)[0])
    rec = record(calc, result, basis, label=list(label), penalty=penalty, free_value=free_value,
                 target=target, held_value=held_value)
    return rec


# ----------------------------------------------------------------------------
# the numbers


def _by_atom(rec):
    return {int(r["atom"]): r for r in rec["constraints"]}


def _gradient(r):
    """``-lambda tau_perp e_perp`` (and the length row's term), rebuilt from tau, theta_0, lambda.

    Written here from the definition and not read from the record's ``gradient``.
    """
    theta0, lam = r["theta_target"], r["penalty"]
    e_par = np.array([np.cos(theta0), np.sin(theta0)])
    e_perp = np.array([-np.sin(theta0), np.cos(theta0)])
    tau = np.array(r["tau"])
    g = -lam * (tau @ e_perp) * e_perp
    if r.get("length_target") is not None:
        g = g - lam * (tau @ e_par - r["length_target"]) * e_par
    return g


def _angular_slope(r):
    """``dE/dtheta`` at fixed ``|tau|``, ``-lambda tau_perp tau_par``, from tau alone."""
    theta0 = r["theta_target"]
    tau = np.array(r["tau"])
    return -r["penalty"] * (tau @ np.array([-np.sin(theta0), np.cos(theta0)])) * (
        tau @ np.array([np.cos(theta0), np.sin(theta0)]))


def pair(r1, r2):
    """The energy step of two held states against four estimates of it, in Ry.

    ``dE``; ``measured``, sum over the irons of ``(g1 + g2)/2 . dtau`` with the
    record's gradient; ``independent``, the same with the gradient rebuilt from tau,
    theta_0 and lambda (:func:`_gradient`); ``angular``, the slope at fixed length times
    the step of the **measured** angle, which drops the radial part and whose sign comes
    from tau_perp alone, so that a potential pushing the wrong way (tau_perp of the
    other sign) reads negative; ``targets``, the same slope times the step of the
    targets, the control the design says is wrong at first order in the miss.
    """
    d_e = r2["energy_Ry"] - r1["energy_Ry"]
    c1, c2 = _by_atom(r1), _by_atom(r2)
    measured = independent = angular = targets = 0.0
    for atom in c1:
        a, b = c1[atom], c2[atom]
        step = np.array(b["tau"]) - np.array(a["tau"])
        measured += 0.5 * (np.array(a["gradient"]) + np.array(b["gradient"])) @ step
        independent += 0.5 * (_gradient(a) + _gradient(b)) @ step
        turn = np.arctan2(b["tau"][1], b["tau"][0]) - np.arctan2(a["tau"][1], a["tau"][0])
        turn = (turn + np.pi) % (2 * np.pi) - np.pi
        angular += 0.5 * (_angular_slope(a) + _angular_slope(b)) * turn
        targets += 0.5 * (a["slope_theta"] + b["slope_theta"]) * (
            b["theta_target"] - a["theta_target"])
    return {"dE": d_e, "measured": measured, "independent": independent,
            "angular": angular, "targets": targets}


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
        p = pair(r1, r2)
        out.append({"dE": p["dE"], "ratio": p["measured"] / p["dE"],
                    "independent_ratio": p["independent"] / p["dE"],
                    "angular_ratio": p["angular"] / p["dE"],
                    "target_ratio": p["targets"] / p["dE"]})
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
