"""Stage 2: the checks of DESIGN.md point 6 on the records of ``runs/`` (no SCF).

    python3 notes/spin-orbital/stage2/analyse.py [k2|k4]

Every energy difference is compared with the sum over the held irons of
``(g1 + g2)/2 . (tau2 - tau1)`` with the measured tau, and with two controls that the
bound has to reject: the slope at fixed length times the target step, and the sign
reversed.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")


def load(name):
    path = os.path.join(RUNS, f"{name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def records(run):
    return {int(r["atom"]): r for r in run["constraints"]}


def pair(r1, r2):
    """(dE, the measured-tau sum, the target control, the reversed sign) in Ry."""
    d_e = r2["energy_Ry"] - r1["energy_Ry"]
    c1, c2 = records(r1), records(r2)
    measured = control = 0.0
    for atom in c1:
        g1, g2 = np.array(c1[atom]["gradient"]), np.array(c2[atom]["gradient"])
        t1, t2 = np.array(c1[atom]["tau"]), np.array(c2[atom]["tau"])
        measured += 0.5 * (g1 + g2) @ (t2 - t1)
        s1, s2 = c1[atom]["slope_theta"], c2[atom]["slope_theta"]
        control += 0.5 * (s1 + s2) * (c2[atom]["theta_target"] - c1[atom]["theta_target"])
    return d_e, measured, control, -measured


def line(label, run):
    if run is None:
        return f"| {label} | missing | | | | | | |"
    c = records(run)
    sheets = run["sheet"]
    parts = []
    for atom in sorted(c):
        r = c[atom]
        parts.append(
            f"{np.degrees(r['theta']) if r['theta'] is not None else float('nan'):.3f} "
            f"/ {r['length']:.4f} / {r['tau_perp']:+.5f} / {r['verdict']} / "
            f"chi_m {sheets[str(atom)]['chi_m_deg']:.1f}")
    return (f"| {label} | {run['energy_Ry']:.9f} | {run['iterations']} | "
            f"{run['converged']} | {run['ns_penalty_energy']:.3e} | "
            + " ; ".join(parts) + f" | {run['wall_s']:.0f} |")


def main():
    mesh = sys.argv[1] if len(sys.argv) > 1 else "k2"
    names = sorted(f[:-5] for f in os.listdir(RUNS) if f.startswith(mesh) and f.endswith(".json"))
    print("| run | E (Ry) | it | conv | penalty (Ry) | per Fe: theta (deg) / abs tau / tau_perp / verdict / chi_m | wall (s) |")
    print("|---|---|---|---|---|---|---|")
    for name in names:
        run = load(name)
        if run.get("constraints"):
            print(line(name, run))
        else:
            sh = run["sheet"]
            desc = " ; ".join(
                f"{sh[a]['theta_deg']:.3f} / {sh[a]['length']:.4f} / chi_m {sh[a]['chi_m_deg']}"
                for a in sorted(sh))
            print(f"| {name} | {run['energy_Ry']:.9f} | {run['iterations']} | {run['converged']} "
                  f"| free | {desc} | {run['wall_s']:.0f} |")
    print()
    for name in names:
        run = load(name)
        if "frozen_minus_total_Ry" in run:
            print(f"frozen - total, {name}: {run['frozen_minus_total_Ry']:+.3e} Ry "
                  f"(penalty {run['ns_penalty_energy']}, {run['frozen_s']:.0f} s)")
    print()
    if mesh == "k2":
        chains = [
            ("targets at lambda 0.25", ["k2_held20_l025", "k2_held25_l025", "k2_held30_l025",
                                        "k2_held35_l025", "k2_held40_l025"]),
            ("lambda at 30 degrees", ["k2_held30_l025", "k2_held30_l1", "k2_held30_l4"]),
            ("two targets, (30, 30) to (30, 0)", ["k2_held30_l025", "k2_held30_0_l025"]),
            ("two targets, (30, 30) to (30, -30)", ["k2_held30_l025", "k2_held30_m30_l025"]),
        ]
    else:
        chains = [("the valley", [f"k4_held{t}" for t in (0, 10, 20, 30, 40, 50, 60)])]
    print("| pair | dE (Ry) | sum (g1+g2)/2 . dtau | ratio | target control ratio | reversed ratio |")
    print("|---|---|---|---|---|---|")
    for label, chain in chains:
        runs = [load(n) for n in chain]
        for (n1, a), (n2, b) in zip(zip(chain, runs), zip(chain[1:], runs[1:])):
            if a is None or b is None:
                continue
            d_e, measured, control, reversed_ = pair(a, b)
            print(f"| {label}: {n1} to {n2} | {d_e:+.4e} | {measured:+.4e} | "
                  f"{measured / d_e:.5f} | {control / d_e if a.get('lam') == b.get('lam') else float('nan'):.5f} | "
                  f"{reversed_ / d_e:.5f} |")
    if mesh == "k2":
        print()
        for lam in ("l025", "l1", "l4"):
            run = load(f"k2_held30_{lam}")
            if run is None:
                continue
            c = records(run)
            print(f"lambda {run['lam']}: lambda tau_perp = "
                  + ", ".join(f"{c[a]['penalty'] * c[a]['tau_perp']:+.5f}" for a in sorted(c))
                  + f"; miss (deg) = "
                  + ", ".join(f"{np.degrees(c[a]['theta'] - c[a]['theta_target']):+.3f}" for a in sorted(c))
                  + f"; iterations {run['iterations']}")


if __name__ == "__main__":
    main()


NEW = {}


def valley():
    """E(theta, theta) at 4x4x4 with the measured angles and slopes, and the off-diagonal points.

    A point enters the fit when the verdict recomputed with the current code
    (:func:`new_verdicts`) is ``'held'`` on both irons.
    """
    NEW.update(new_verdicts("k4_held"))
    base = load("k4_held0")
    if base is None:
        return
    e0 = base["energy_Ry"]
    rows = []
    print("\n| target (deg) | theta measured, Fe1 / Fe2 (deg) | abs tau | abs m | E - E(0) (mRy) | dE/dtheta, both irons (mRy/rad) | lambda tau_perp | verdict | chi_m (deg) | gap (eV) | it | wall (s) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for t in (0, 10, 20, 30, 40, 50, 60, 120):
        run = load(f"k4_held{t}")
        if run is None:
            continue
        c = records(run)
        thetas = [np.degrees(c[a]["theta"]) for a in sorted(c)]
        slope = sum(c[a]["slope_theta"] for a in c)
        gap = run["gap"]["gap_eV"] if isinstance(run["gap"], dict) else float("nan")
        chis = [run["sheet"][str(a)]["chi_m_deg"] for a in sorted(c)]
        sh = run["sheet"]["2"]
        print(f"| {t} | {thetas[0]:.3f} / {thetas[1]:.3f} | {sh['length']:.4f} | "
              f"{float(np.hypot(*sh['m'])):.4f} | {1e3 * (run['energy_Ry'] - e0):+.4f} | "
              f"{1e3 * slope:+.4f} | {c[2]['penalty'] * c[2]['tau_perp']:+.2e} | "
              f"{c[2]['verdict']}, {c[3]['verdict']} | "
              + " / ".join("none" if x is None else f"{x:.1f}" for x in chis)
              + f" | {gap:.3f} | {run['iterations']} | {run['wall_s']:.0f} |")
        verdict_now = NEW.get(f"k4_held{t}")
        held_now = (all(r.verdict == "held" for r in verdict_now[0]) if verdict_now
                    else all(c[a]["verdict"] == "held" for a in c))
        if t <= 60 and held_now:
            rows.append((np.radians(np.mean(thetas)), run["energy_Ry"] - e0, slope))
    if len(rows) >= 3:
        theta = np.array([r[0] for r in rows])
        energy = np.array([r[1] for r in rows])
        slope = np.array([r[2] for r in rows])
        # E = a + b cos 3 theta + c cos 6 theta, fitted to the energies and the slopes at once
        design = np.vstack([
            np.column_stack([np.ones_like(theta), np.cos(3 * theta), np.cos(6 * theta)]),
            np.column_stack([np.zeros_like(theta), -3 * np.sin(3 * theta), -6 * np.sin(6 * theta)]),
        ])
        target = np.concatenate([energy, slope])
        coef, *_ = np.linalg.lstsq(design, target, rcond=None)
        fit = design @ coef
        print(f"\nfit E = a + b cos 3theta + c cos 6theta to {len(rows)} energies and slopes: "
              f"a = {1e3 * coef[0]:+.4f}, b = {1e3 * coef[1]:+.4f}, c = {1e3 * coef[2]:+.4f} mRy; "
              f"largest residual {1e3 * np.abs(fit - target).max():.4f} (mRy or mRy/rad)")
        only = np.linalg.lstsq(design[: len(rows)], energy, rcond=None)[0]
        print(f"the same fitted to the energies alone: a = {1e3 * only[0]:+.4f}, "
              f"b = {1e3 * only[1]:+.4f}, c = {1e3 * only[2]:+.4f} mRy; its slopes against the "
              f"measured ones: largest gap {1e3 * np.abs(design[len(rows):] @ only - slope).max():.4f} mRy/rad")
    print("\n| targets (deg) | theta measured, Fe1 / Fe2 | abs tau, Fe1 / Fe2 | abs m | E - E(0) (mRy) | slope_theta per iron (mRy/rad) | verdicts | chi_m | gap (eV) | it |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for a, b in ((0, 120), (0, 240), (0, 60), (60, 180), (30, 150), (30, 270)):
        run = load(f"k4_held{a}_{b}")
        if run is None:
            continue
        c = records(run)
        gap = run["gap"]["gap_eV"] if isinstance(run["gap"], dict) else float("nan")
        print(f"| ({a}, {b}) | " + " / ".join(f"{np.degrees(c[x]['theta']):.3f}" for x in sorted(c))
              + " | " + " / ".join(f"{c[x]['length']:.4f}" for x in sorted(c))
              + " | " + " / ".join(f"{float(np.hypot(*run['sheet'][str(x)]['m'])):.4f}" for x in sorted(c))
              + f" | {1e3 * (run['energy_Ry'] - e0):+.4f} | "
              + " / ".join(f"{1e3 * c[x]['slope_theta']:+.4f}" for x in sorted(c))
              + " | " + ", ".join(c[x]["verdict"] for x in sorted(c)) + " | "
              + " / ".join("none" if run['sheet'][str(x)]['chi_m_deg'] is None
                           else f"{run['sheet'][str(x)]['chi_m_deg']:.1f}" for x in sorted(c))
              + f" | {gap:.3f} | {run['iterations']} |")




def new_verdicts(prefix):
    """The records of every held run recomputed from its stored ns with the current code.

    REVIEW.md F1: the verdict now tests the miss, the polarization of the doublet and the
    channel. The basis is the cubic one of the harness, rebuilt on the cell of the guide;
    tau is compared with the JSON record first, so a different basis would show.
    """
    from types import SimpleNamespace

    from defuqumat.hubbard.ftm import build_constraints, orbital_constraint_records
    from defuqumat.hubbard.orbitals import OrbitalBasis
    from defuqumat.io.pwin import parse_pw_input
    from defuqumat.system.builder import build_system

    root = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
    system = build_system(parse_pw_input(open(os.path.join(
        root, "docs", "figures", "dft-plus-u_feo", "feo.in")).read()))
    cubic = np.diag([1.0, 0.0, 0.0, 1.0, 0.0])
    basis = OrbitalBasis.build(system, {2: 2, 3: 2}, {2: cubic, 3: cubic})
    setup = SimpleNamespace(noncolin=False, ldmx=5, atoms=(2, 3), ldims=(5, 5))
    out = {}
    for name in sorted(f[:-5] for f in os.listdir(RUNS)
                       if f.startswith(prefix) and f.endswith(".json")):
        run = load(name)
        if not run.get("constraints") or not os.path.exists(os.path.join(RUNS, name + ".npz")):
            continue
        ns = np.load(os.path.join(RUNS, name + ".npz"))["ns"]
        entries = []
        for r in run["constraints"]:
            a, b = basis.doublet_vectors(int(r["atom"]), 0).T
            entries.append((int(r["atom"]), r["spin"], tuple(a), tuple(b), r["theta_target"],
                            r["penalty"], r["length_target"], "minority"))
        constraint = build_constraints(setup, (), 1.0, [], orbital=tuple(entries), nspin=2)
        records = orbital_constraint_records(ns, constraint)
        gap = max(float(np.abs(np.array(r.tau) - np.array(o["tau"])).max())
                  for r, o in zip(records, run["constraints"]))
        out[name] = (records, [o["verdict"] for o in run["constraints"]], gap)
    return out


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "verdicts":
    print("\n| run | verdict before | verdict now | miss (deg) | polarization | tau against the JSON |")
    print("|---|---|---|---|---|---|")
    for name, (now, old, gap) in new_verdicts(sys.argv[1]).items():
        print(f"| {name} | {', '.join(old)} | {', '.join(r.verdict for r in now)} | "
              + ", ".join("none" if r.miss is None else f"{np.degrees(r.miss):+.3f}" for r in now)
              + " | " + ", ".join(f"{r.polarization:.3f}" for r in now) + f" | {gap:.1e} |")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "k4":
    valley()
