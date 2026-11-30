"""Stage 2: one FeO run held (or free) on the e_g' doublet, with its record.

Usage (from the worktree root, PYTHONPATH on the worktree):

    python -u notes/spin-orbital/stage2/feo_held.py NAME --kmesh 2 --targets 30,30 --lam 1
        [--seed 30,30] [--free] [--release] [--group] [--frozen] [--conv 1e-11]
        [--beta 0.3] [--maxit 300]

The cell is FeO of the guide (``stage1/feo_common.feo``), nosym unless ``--group``.
Targets and seeds are in degrees, one per iron (Fe1 = atom 2, Fe2 = atom 3). The seed of
an angle is on the sheet of DESIGN.md point 6: ``cos(b0) u + sin(b0) (cos chi a + sin chi
b)``, ``u`` the a1g vector of the cubic basis, ``b0 = 64`` degrees and ``chi`` the one of
``theta/2``, ``theta/2 + 180`` nearest to 0, 120 or 240 degrees; on the rim (60, 180,
300) it is ``doublet_seed``. ``--free`` runs the seed with no constraint. ``--release``
releases the held state after it converges (``without_orbital_constraints``).
``--group`` runs under the group that keeps the seed (``with_seed_group``) instead of
nosym. ``--frozen`` evaluates ``frozen_energy`` of the free calculation at the final
states. Writes ``runs/NAME.json`` and ``runs/NAME.npz`` beside this file.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage1"))
from feo_common import feo, gap_report  # noqa: E402  (prints defuqumat.__file__)

from defuqumat.hubbard.occupations import seed_occupations  # noqa: E402
from defuqumat.hubbard.orbitals import OrbitalBasis, complete_orbitals, doublet_seed  # noqa: E402

CUBIC = np.diag([1.0, 0.0, 0.0, 1.0, 0.0])
FE = (2, 3)
T2G, A1G = 0, 2
BETA0 = np.radians(64.0)
OUT = os.path.join(HERE, "runs")


def seed_vector(basis, atom, theta_deg):
    """The seed orbital of the angle ``theta_deg`` on the sheet of DESIGN.md point 6."""
    theta = float(theta_deg) % 360.0
    if min(abs(theta - r) for r in (60.0, 180.0, 300.0)) < 1e-9:
        return np.real(doublet_seed(basis, atom, T2G, np.radians(theta))), None
    half = theta / 2.0
    diagonals = (0.0, 120.0, 240.0, 360.0)
    chi = min((half, half + 180.0),
              key=lambda c: min(abs((c % 360.0) - d) for d in diagonals))
    u = basis.vectors[atom][A1G][:, 0]
    a, b = basis.doublet_vectors(atom, T2G).T
    c = np.radians(chi)
    return np.cos(BETA0) * u + np.sin(BETA0) * (np.cos(c) * a + np.sin(c) * b), chi % 360.0


def seed_ns(calculation, basis, angles):
    seeds = {}
    for atom, angle in zip(FE, angles):
        v, _ = seed_vector(basis, atom, angle)
        seeds[atom] = (np.ones(5), [1.0, 0.0, 0.0, 0.0, 0.0], complete_orbitals(v))
    return np.asarray(seed_occupations(calculation, seeds))


def sheet(ns, setup, basis):
    """Per iron: the minority channel, tau, theta and chi_m of the a1g-doublet block."""
    out = {}
    ns = np.asarray(ns)
    for slot, atom in enumerate(setup.atoms):
        atom = int(atom)
        minority = 1 if np.trace(ns[0, slot]) >= np.trace(ns[1, slot]) else 0
        n = ns[minority, slot, :5, :5]
        u = basis.vectors[atom][A1G][:, 0]
        a, b = basis.doublet_vectors(atom, T2G).T
        tz = float(a @ n @ a - b @ n @ b)
        tx = float(a @ n @ b + b @ n @ a)
        m = (float(u @ n @ a), float(u @ n @ b))
        out[atom] = {
            "minority": minority, "tau": (tz, tx), "length": float(np.hypot(tz, tx)),
            "theta_deg": float(np.degrees(np.arctan2(tx, tz))) if np.hypot(tz, tx) > 1e-3 else None,
            "m": m, "chi_m_deg": float(np.degrees(np.arctan2(m[1], m[0])) % 360.0)
            if np.hypot(*m) > 1e-3 else None,
            "a1g": float(u @ n @ u),
        }
    return out


def record(calc, result, basis, extra):
    setup = calc.calculation.hubbard
    rec = {
        "energy_Ry": float(result.total_energy),
        "iterations": int(result.iterations),
        "converged": bool(result.converged),
        "ns_penalty_energy": result.ns_penalty_energy,
        "constraints": [
            {k: (v if not isinstance(v, tuple) else list(v)) for k, v in r.__dict__.items()}
            for r in result.orbital_constraints],
        "sheet": {str(k): v for k, v in sheet(result.ns, setup, basis).items()},
        "ns_distance_from_start": result.ns_distance_from_start,
        "smearing_Ry": float(result.energy_terms.get("smearing", 0.0)),
    }
    try:
        rec["gap"] = gap_report(result, nelec_per_spin=14)
    except Exception as error:  # a metal on the mesh: record, do not fix
        rec["gap"] = f"{type(error).__name__}: {error}"
    rec.update(extra)
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--kmesh", type=int, default=2)
    p.add_argument("--targets", default="30,30")
    p.add_argument("--seed", default=None)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--free", action="store_true")
    p.add_argument("--release", action="store_true")
    p.add_argument("--group", action="store_true")
    p.add_argument("--frozen", action="store_true")
    p.add_argument("--conv", type=float, default=1e-11)
    p.add_argument("--beta", type=float, default=None)
    p.add_argument("--maxit", type=int, default=300)
    args = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    targets = [float(x) for x in args.targets.split(",")]
    seeds = [float(x) for x in (args.seed or args.targets).split(",")]

    t0 = time.time()
    parent = feo(kmesh=(args.kmesh,) * 3, nosym=not args.group)
    basis = OrbitalBasis.from_calculation(parent, reference={a: CUBIC for a in FE})
    if args.group:
        start = seed_ns(parent.calculation, basis, seeds)
        parent = parent.with_seed_group(start)
        print("group in force:", parent.calculation.symmetries.nsym, "operations,",
              len(parent.calculation.system.kpoints.weights), "k-points", flush=True)
    if args.free:
        calc = parent
    else:
        calc = parent.with_orbital_constraint(
            basis, {a: (T2G, np.radians(t)) for a, t in zip(FE, targets)}, penalty=args.lam)
    t1 = time.time()
    calc.calculation
    t_build = time.time() - t1
    start = seed_ns(calc.calculation, basis, seeds)
    options = dict(starting_ns=start, conv_thr=args.conv, max_iterations=args.maxit,
                   verbose=True)
    if args.beta is not None:
        options["mixing_beta"] = args.beta
    t2 = time.time()
    result = calc.get_scf(**options)
    wall = time.time() - t2
    extra = {
        "name": args.name, "kmesh": args.kmesh, "targets_deg": targets, "seed_deg": seeds,
        "seed_chi_deg": [seed_vector(basis, a, s)[1] for a, s in zip(FE, seeds)],
        "lam": None if args.free else args.lam, "free": args.free, "group": args.group,
        "conv_thr": args.conv, "beta": args.beta, "wall_s": wall, "build_s": t_build,
        "setup_s": t1 - t0, "nk": int(len(calc.calculation.system.kpoints.weights)),
        "nsym": int(calc.calculation.symmetries.nsym) if calc.calculation.use_symmetry else 1,
    }
    rec = record(calc, result, basis, extra)
    if args.frozen:
        from defuqumat.forces.energy import frozen_energy, state_from_result

        free_calc = calc.without_orbital_constraints().calculation if not args.free \
            else calc.calculation
        t3 = time.time()
        frozen = float(frozen_energy(free_calc, free_calc.system.structure.positions,
                                     state_from_result(result)))
        rec["frozen_energy_Ry"] = frozen
        rec["frozen_minus_total_Ry"] = frozen - float(result.total_energy)
        rec["frozen_s"] = time.time() - t3
    print(json.dumps({k: rec[k] for k in ("energy_Ry", "iterations", "converged",
                                          "ns_penalty_energy", "sheet")}, indent=1), flush=True)
    for r in rec["constraints"]:
        print(" ", r, flush=True)
    np.savez(os.path.join(OUT, f"{args.name}.npz"), ns=np.asarray(result.ns),
             start=start, eigenvalues=np.asarray(result.eigenvalues_by_spin))
    with open(os.path.join(OUT, f"{args.name}.json"), "w") as fh:
        json.dump(rec, fh, indent=1, default=str)

    if args.release:
        free = calc.without_orbital_constraints()
        t4 = time.time()
        released = free.get_scf(conv_thr=args.conv, max_iterations=args.maxit, verbose=True)
        wall = time.time() - t4
        rel = record(free, released, basis, {"name": args.name + "_release",
                                             "wall_s": wall, "released_from": args.name})
        print(json.dumps({k: rel[k] for k in ("energy_Ry", "iterations", "converged",
                                              "ns_distance_from_start", "sheet")}, indent=1),
              flush=True)
        np.savez(os.path.join(OUT, f"{args.name}_release.npz"), ns=np.asarray(released.ns))
        with open(os.path.join(OUT, f"{args.name}_release.json"), "w") as fh:
            json.dump(rel, fh, indent=1, default=str)


if __name__ == "__main__":
    main()
