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
