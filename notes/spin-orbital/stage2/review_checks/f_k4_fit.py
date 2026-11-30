"""Review check F: E(theta, theta) of FeO at 4x4x4, refitted from runs/k4_*.json.

1. The fit a + b cos 3theta + c cos 6theta at the MEASURED angle of each iron: energies
   alone, slopes alone, both, with and without the rim point at 60 degrees, and with a
   cos 9theta term. The slope of E(theta, theta) is the sum of the two irons' slope_theta
   plus the radial part slope_length d|tau|/dtheta, which is printed.
2. What the site group allows: a sin 3theta term must vanish. It is fitted to the slopes.
3. The points off the diagonal: the pairs that symmetry makes equal, and the differences
   E(theta, theta + 120) - E(theta, theta), which have no single-ion part.
4. The sheet of each fitted point (chi_m against theta/2).

    python3 notes/spin-orbital/stage2/review_checks/f_k4_fit.py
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


targets = (0, 10, 20, 30, 40, 50, 60)
runs = [load(f"k4_held{t}") for t in targets]
e0 = runs[0]["energy_Ry"]
theta = np.array([np.mean([r["theta"] for r in run["constraints"]]) for run in runs])
split = np.array([abs(run["constraints"][0]["theta"] - run["constraints"][1]["theta"]) for run in runs])
energy = 1e3 * np.array([run["energy_Ry"] - e0 for run in runs])
slope = 1e3 * np.array([sum(r["slope_theta"] for r in run["constraints"]) for run in runs])
length = np.array([np.mean([r["length"] for r in run["constraints"]]) for run in runs])
radial = 1e3 * np.array([sum(r["slope_length"] for r in run["constraints"]) for run in runs])
dlen = np.gradient(length, theta)
print("=== the data (mRy, mRy/rad) ===")
print(" target  theta (deg)   |theta_Fe1 - theta_Fe2| (rad)   E - E(0)   slope_theta sum   radial part of dE/dtheta   |tau|")
for i, t in enumerate(targets):
    print(f"  {t:3d}   {np.degrees(theta[i]):9.4f}   {split[i]:.1e}   {energy[i]:+8.4f}   {slope[i]:+8.4f}   "
          f"{radial[i] * dlen[i]:+.5f}   {length[i]:.4f}")


def design(th, terms):
    cols_e, cols_s = [np.ones_like(th)], [np.zeros_like(th)]
    for kind, n in terms:
        if kind == "cos":
            cols_e.append(np.cos(n * th)); cols_s.append(-n * np.sin(n * th))
        else:
            cols_e.append(np.sin(n * th)); cols_s.append(n * np.cos(n * th))
    return np.column_stack(cols_e), np.column_stack(cols_s)


def fit(label, keep, terms, use):
    th, en, sl = theta[keep], energy[keep], slope[keep]
    de, ds = design(th, terms)
    if use == "energies":
        a, y = de, en
    elif use == "slopes":
        a, y = ds[:, 1:], sl
    else:
        a, y = np.vstack([de, ds]), np.concatenate([en, sl])
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    if use == "slopes":
        coef = np.concatenate([[np.nan], coef])
    full_e, full_s = design(theta, terms)
    c = np.nan_to_num(coef)
    res_e = energy - full_e @ c
    if use == "slopes":
        res_e = res_e - res_e[0]
    res_s = slope - full_s @ c
    names = ["a"] + [f"{k}{n}" for k, n in terms]
    print(f"  {label:44s} " + ", ".join(f"{n} = {v:+.4f}" for n, v in zip(names, coef))
          + f" | max residual: energies {np.abs(res_e).max():.4f} mRy, slopes {np.abs(res_s).max():.4f} mRy/rad")
    return coef


print("\n=== 1. the fits (mRy) ===")
everything = np.ones(len(targets), dtype=bool)
no_rim = everything.copy(); no_rim[-1] = False
two = [("cos", 3), ("cos", 6)]
fit("energies and slopes, 7 points", everything, two, "both")
fit("energies alone, 7 points", everything, two, "energies")
fit("slopes alone, 7 points", everything, two, "slopes")
fit("energies and slopes, without the rim", no_rim, two, "both")
fit("energies alone, without the rim", no_rim, two, "energies")
fit("slopes alone, without the rim", no_rim, two, "slopes")
fit("energies and slopes, cos 3, 6, 9", everything, two + [("cos", 9)], "both")
fit("energies alone, cos 3 only", everything, [("cos", 3)], "energies")
print("\n=== 2. a sin 3theta term, which the mirror forbids ===")
fit("slopes alone, cos 3, cos 6, sin 3", everything, two + [("sin", 3)], "slopes")
fit("energies and slopes, cos 3, cos 6, sin 3", everything, two + [("sin", 3)], "both")

print("\n=== 3. off the diagonal (mRy against (0, 0)) ===")
off = {name: load(f"k4_held{name}") for name in ("0_120", "0_240", "0_60", "60_180", "30_150", "30_270")}
for name, run in off.items():
    c = by_atom(run)
    print(f"  ({name:7s}): E = {1e3 * (run['energy_Ry'] - e0):+.4f}; theta "
          + " / ".join(f"{np.degrees(c[a]['theta']):8.3f}" for a in (2, 3))
          + "; |tau| " + " / ".join(f"{c[a]['length']:.4f}" for a in (2, 3))
          + "; |m| " + " / ".join(f"{np.hypot(*run['sheet'][str(a)]['m']):.4f}" for a in (2, 3))
          + "; chi_m " + " / ".join(f"{run['sheet'][str(a)]['chi_m_deg']:.1f}" for a in (2, 3))
          + f"; slope_theta {1e3 * c[2]['slope_theta']:+.4f} / {1e3 * c[3]['slope_theta']:+.4f} mRy/rad"
          + f"; it {run['iterations']}")
print(f"  mirror: E(0,120) - E(0,240) = {1e3 * (off['0_120']['energy_Ry'] - off['0_240']['energy_Ry']):+.2e} mRy")
print(f"  threefold and exchange of the irons: E(30,150) - E(30,270) = "
      f"{1e3 * (off['30_150']['energy_Ry'] - off['30_270']['energy_Ry']):+.2e} mRy")
print(f"  period: E(120,120) - E(0,0) = {1e3 * (load('k4_held120')['energy_Ry'] - e0):+.2e} mRy")
diag = dict(zip(targets, energy))
print("  E(theta, theta + 120) - E(theta, theta), no single-ion part by the threefold axis:")
for t, name in ((0, "0_120"), (30, "30_150"), (60, "60_180")):
    print(f"    theta = {t:2d}: {1e3 * (off[name]['energy_Ry'] - e0) - diag[t]:+.4f} mRy")
# the lowest harmonics the threefold axis and the exchange allow between two irons:
# J cos(tA - tB) + K [cos(2 tA + tB) + cos(tA + 2 tB)]: the difference is -1.5 J - 3 K cos 3 theta
d0 = 1e3 * (off["0_120"]["energy_Ry"] - e0) - diag[0]
d60 = 1e3 * (off["60_180"]["energy_Ry"] - e0) - diag[60]
J, K = -(d0 + d60) / 3.0, (d60 - d0) / 6.0
print(f"    with J cos(tA - tB) + K [cos(2tA + tB) + cos(tA + 2tB)]: J = {J:+.4f}, K = {K:+.4f} mRy from 0 and 60; "
      f"predicts {-1.5 * J:+.4f} at 30 (measured {1e3 * (off['30_150']['energy_Ry'] - e0) - diag[30]:+.4f})")
print(f"    on the diagonal the same K gives 2 K cos 3theta = {2 * K:+.4f} cos 3theta of the fitted b")

print("\n=== 4. the sheet of each fitted point ===")
for t, run in zip(targets, runs):
    s = run["sheet"]
    print(f"  {t:2d}: chi_m {s['2']['chi_m_deg']:7.2f} / {s['3']['chi_m_deg']:7.2f}, theta/2 = "
          f"{s['2']['theta_deg'] / 2:6.2f}; |m| {np.hypot(*s['2']['m']):.4f}; a1g filling {s['2']['a1g']:.3f}; "
          f"gap {run['gap']['gap_eV']:.3f} eV; verdicts {[r['verdict'] for r in run['constraints']]}")
