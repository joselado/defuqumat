"""Review check D: every run of runs/ in one table, from the JSON files alone.

    python3 notes/spin-orbital/stage2/review_checks/d_runs_table.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")

names = sorted(f[:-5] for f in os.listdir(RUNS) if f.endswith(".json"))
print(f"{'run':24s} {'E (Ry)':>17s} it conv   lam  targets   seeds   | per iron: theta / |tau| / tau_perp / |m| / chi_m / a1g / verdict / minority | gap eV | n_frac | smear")
for name in names:
    run = json.load(open(os.path.join(RUNS, name + ".json")))
    c = {int(r["atom"]): r for r in run.get("constraints", [])}
    parts = []
    for atom in ("2", "3"):
        s = run["sheet"][atom]
        r = c.get(int(atom))
        m = float(np.hypot(*s["m"]))
        chi = s["chi_m_deg"]
        theta = s["theta_deg"]
        parts.append(f"{theta if theta is None else round(theta, 3)} / {s['length']:.4f} / "
                     f"{(r['tau_perp'] if r else float('nan')):+.5f} / {m:.4f} / "
                     f"{chi if chi is None else round(chi, 2)} / {s['a1g']:.3f} / "
                     f"{r['verdict'] if r else '-'} / {r['is_minority'] if r else '-'}")
    gap = run.get("gap")
    g = f"{gap['gap_eV']:.3f}" if isinstance(gap, dict) else str(gap)[:30]
    nf = gap.get("n_fractional_occupations") if isinstance(gap, dict) else "?"
    print(f"{name:24s} {run['energy_Ry']:17.10f} {run['iterations']:3d} {str(run['converged'])[0]} "
          f"{str(run.get('lam')):>5s} {str(run.get('targets_deg')):>14s} {str(run.get('seed_deg')):>14s} | "
          + " ; ".join(parts) + f" | {g} | {nf} | {run.get('smearing_Ry', 0):.1e}")
