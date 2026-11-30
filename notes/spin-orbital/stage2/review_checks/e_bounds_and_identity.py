"""Review check E: the constants of the slow file and the slope identity, from runs/*.json.

1. Every constant of tests/regression/test_feo_held_orbital.py recomputed from the
   records, with the ratio bound / measured.
2. The slope identity at steps of 5, 10, 15 and 20 degrees: a trapezoid error falls as
   the step squared, a systematic one does not.
3. Check 11: what dE - sum g . dtau is for two runs of one state, and for two runs that
   are NOT one state (neighbours of the chain), so that one sees what GROUP_FIRST rejects.
4. The same identity along the 4x4x4 valley.

    python3 notes/spin-orbital/stage2/review_checks/e_bounds_and_identity.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")


def load(name):
    return json.load(open(os.path.join(RUNS, name + ".json")))


def by_atom(run):
    return {int(r["atom"]): r for r in run["constraints"]}


def pair(r1, r2):
    d_e = r2["energy_Ry"] - r1["energy_Ry"]
    c1, c2 = by_atom(r1), by_atom(r2)
    trapezoid = left = right = target = angular = 0.0
    for atom in c1:
        g1, g2 = np.array(c1[atom]["gradient"]), np.array(c2[atom]["gradient"])
        dtau = np.array(c2[atom]["tau"]) - np.array(c1[atom]["tau"])
        trapezoid += 0.5 * (g1 + g2) @ dtau
        left += g1 @ dtau
        right += g2 @ dtau
        target += 0.5 * (c1[atom]["slope_theta"] + c2[atom]["slope_theta"]) * (
            c2[atom]["theta_target"] - c1[atom]["theta_target"])
        angular += 0.5 * (c1[atom]["slope_theta"] + c2[atom]["slope_theta"]) * (
            c2[atom]["theta"] - c1[atom]["theta"])
    return d_e, trapezoid, left, right, target, angular


def same_state(r1, r2, turn_deg=0.0):
    turn = np.radians(-turn_deg)
    rot = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    d_e = r2["energy_Ry"] - r1["energy_Ry"]
    first = 0.0
    radial = perp = 0.0
    for a, b in zip(r1["constraints"], r2["constraints"]):
        tau_b, g_b = rot @ np.array(b["tau"]), rot @ np.array(b["gradient"])
        dtau = tau_b - np.array(a["tau"])
        first += 0.5 * (np.array(a["gradient"]) + g_b) @ dtau
        t0 = a["theta_target"]
        radial = max(radial, abs(dtau @ np.array([np.cos(t0), np.sin(t0)])))
        perp = max(perp, abs(dtau @ np.array([-np.sin(t0), np.cos(t0)])))
    return d_e, d_e - first, radial, perp


free, held, group, image = load("k2_free30"), load("k2_held30_l1"), load("k2_group30_l1"), load("k2_held150_l1")
release = load("k2_held30_l1_release")
print("=== 1. the constants ===")


def line(name, bound, measured, kind="floor"):
    print(f"  {name:18s} bound {bound:<10.3g} measured {measured:<12.4g} bound/measured {bound / abs(measured):8.2f}  ({kind})")


line("THETA_FREE", 3e-3, max(abs(s["theta_deg"]) for s in free["sheet"].values()))
line("MISS_HELD", 1.0, max(abs(np.degrees(r["theta"] - r["theta_target"])) for r in held["constraints"]), "ceiling")
print(f"  ABOVE_FREE         window (1.5e-3, 2.5e-3) measured {held['energy_Ry'] - free['energy_Ry']:.6e}")
line("RELEASE_DISTANCE", 0.1, min(release["ns_distance_from_start"].values()), "lower bound")
line("RELEASE_THETA", 1e-2, max(abs(s["theta_deg"]) for s in release["sheet"].values()))
line("RELEASE_ENERGY", 6e-11, release["energy_Ry"] - free["energy_Ry"])
chain = [load(f"k2_held{t}_l025") for t in (20, 25, 30, 35, 40)]
ratios = [pair(a, b) for a, b in zip(chain, chain[1:])]
print("  RATIO 0.01: |trapezoid/dE - 1| =", [f"{abs(p[1] / p[0] - 1):.5f}" for p in ratios])
print("  CONTROL 0.03: |target/dE - 1| =", [f"{abs(p[4] / p[0] - 1):.5f}" for p in ratios])
print("  (not asserted) slope_theta x measured dtheta, no radial part: |ratio - 1| =",
      [f"{abs(p[5] / p[0] - 1):.5f}" for p in ratios])
lams = [load("k2_held30_l025"), held, load("k2_held30_l4")]
values = np.array([[r["penalty"] * r["tau_perp"] for r in run["constraints"]] for run in lams])
print("  LAMBDA_TAU 0.05: lambda tau_perp =", np.round(values, 6).tolist(),
      " spread/mean", np.ptp(values) / abs(values.mean()))
misses = np.array([np.mean([np.degrees(r["theta"] - r["theta_target"]) for r in run["constraints"]]) * run["lam"]
                   for run in lams])
print("    miss x lambda =", np.round(misses, 5).tolist(), " spread/mean", np.ptp(misses) / abs(misses.mean()))
print("  LAMBDA_RATIO 0.01: |ratio - 1| =", [f"{abs(pair(a, b)[1] / pair(a, b)[0] - 1):.2e}"
                                              for a, b in zip(lams, lams[1:])])
for name in ("k2_held30_l025", "k2_held30_l1", "k2_free30", "k2_group30_l1", "k2_held150_l1", "k2_held30_l4"):
    run = load(name)
    if "frozen_minus_total_Ry" in run:
        print(f"  FROZEN 1e-10: {name}: frozen - total = {run['frozen_minus_total_Ry']:+.2e} "
              f"(penalty {run['ns_penalty_energy']}), bound/measured {1e-10 / abs(run['frozen_minus_total_Ry']):.0f}")
for label, other, turn in (("group of the seed", group, 0.0), ("image at 150", image, 120.0)):
    d_e, residual, radial, perp = same_state(held, other, turn)
    print(f"  GROUP 5e-8 / GROUP_FIRST 2e-10, {label}: dE = {d_e:+.3e} (x{5e-8 / abs(d_e):.1f}), "
          f"dE - first = {residual:+.2e} (x{2e-10 / abs(residual):.1f}); |dtau| along the target {radial:.1e}, "
          f"across it {perp:.1e}")
turns = [np.degrees(b["theta"] - a["theta"]) - 120.0 for a, b in zip(held["constraints"], image["constraints"])]
print("  TURN 1e-3: theta(150) - theta(30) - 120 =", [f"{t:+.2e}" for t in turns],
      f" bound/measured {1e-3 / max(abs(t) for t in turns):.0f}")
base = load("k2_held30_l025")
for other in ("k2_held30_25_l025", "k2_held35_25_l025", "k2_held30_0_l025", "k2_held30_m30_l025"):
    p = pair(base, load(other))
    print(f"  two irons, (30,30) to {other}: dE {p[0]:+.3e}, |ratio - 1| {abs(p[1] / p[0] - 1):.5f}, "
          f"|target ratio - 1| {abs(p[4] / p[0] - 1):.5f}, reversed {-p[1] / p[0]:+.3f}")

print("\n=== 2. the identity against the step (lambda = 0.25 Ry, targets 20 to 40) ===")
for step in (1, 2, 3, 4):
    out = []
    for i in range(len(chain) - step):
        p = pair(chain[i], chain[i + step])
        out.append((p[1] / p[0] - 1, p[2] / p[0] - 1, p[3] / p[0] - 1))
    print(f"  step {5 * step:2d} degrees: trapezoid/dE - 1 = {[f'{o[0]:+.5f}' for o in out]}; "
          f"left rule {[f'{o[1]:+.4f}' for o in out]}; right rule {[f'{o[2]:+.4f}' for o in out]}")
# the absolute error of the trapezoid in Ry, against the first-order noise of a held total
for a, b in zip(chain, chain[1:]):
    p = pair(a, b)
    print(f"  5 degrees: dE {p[0]:+.4e} Ry, trapezoid - dE {p[1] - p[0]:+.2e} Ry")

print("\n=== 3. what GROUP_FIRST rejects: two different states through check_same_state ===")
for a, b in (("k2_held30_l025", "k2_held35_l025"), ("k2_held30_l025", "k2_held30_l1"),
             ("k2_held30_l1", "k2_held30_l4"), ("k2_held30_l025", "k2_held30_25_l025")):
    d_e, residual, radial, perp = same_state(load(a), load(b))
    print(f"  {a} against {b}: dE = {d_e:+.3e}, dE - first = {residual:+.2e} "
          f"(GROUP 5e-8 {'passes' if abs(d_e) < 5e-8 else 'fails'}, GROUP_FIRST 2e-10 "
          f"{'passes' if abs(residual) < 2e-10 else 'fails'})")

print("\n=== 4. the same identity along the 4x4x4 valley (lambda = 1 Ry) ===")
valley = [load(f"k4_held{t}") for t in (0, 10, 20, 30, 40, 50, 60)]
for (t1, a), (t2, b) in zip(zip(range(0, 70, 10), valley), zip(range(10, 70, 10), valley[1:])):
    p = pair(a, b)
    print(f"  {t1:2d} to {t2:2d}: dE {1e3 * p[0]:+.4f} mRy, trapezoid/dE {p[1] / p[0]:.5f}, "
          f"target control {p[4] / p[0]:.5f}, angular only {p[5] / p[0]:.5f}")
for name in ("k4_held0", "k4_held30", "k4_held60", "k4_held0_60", "k4_held30_150"):
    run = load(name)
    print(f"  {name}: conv_thr {run['conv_thr']}, beta {run['beta']}, lam {run['lam']}, nk {run['nk']}, "
          f"nsym {run['nsym']}, wall {run['wall_s']:.0f} s")
