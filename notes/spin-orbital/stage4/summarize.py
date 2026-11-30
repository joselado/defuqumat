"""Print the tables of RECORD.md from the onsite_*.json files beside this script."""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FE = {"2": "Fe1", "3": "Fe2"}

for path in sorted(glob.glob(os.path.join(HERE, "onsite_*.json"))):
    if len(sys.argv) > 1 and not any(a in path for a in sys.argv[1:]):
        continue
    d = json.load(open(path))
    print(f"\n## {os.path.basename(path)}: state {d['state']}, {d['mode']}, k{d['kmesh']}, "
          f"frozen to E_F + {d.get('froz_above_ef_eV', 2.0)} eV; nsym in force {d['nsym_in_force']}, "
          f"seed group {d['nsym_seed_group']}")
    s = d["scf"]
    print(f"SCF E = {s['energy_Ry']:.9f} Ry, {s['iterations']} it, converged {s['converged']}, "
          f"E_F {s['fermi_eV']:.4f} eV")
    print("| run | nsym | fallback | conv | eta2 off (eV) | eta2 mesh | Omega (A^2) | atom | "
          "levels (eV) | gaps (eV) | res D3d (eV) | res seed (eV) | a1g-E | eg' tl | eg tl | copies sv |")
    for key, r in d["runs"].items():
        if "error" in r:
            print(f"| {key} | error: {r['error'][:150]} |")
            continue
        if "eta2_off_mesh_eV" not in r:
            continue
        for a, x in r["atoms"].items():
            print(f"| {key} | {r['nsym']} | {'yes' if r['fallback'] else '-'} | {r['converged']} | "
                  f"{r['eta2_off_mesh_eV']:.4f} | {r['eta2_mesh_points_eV']:.1e} | "
                  f"{r['omega_A2']['omega_total']:.3f} | {FE[a]} | "
                  f"{' '.join(f'{v:.4f}' for v in x['eigenvalues_eV'])} | "
                  f"{' '.join(f'{v:.1e}' for v in x['gaps_eV'])} | "
                  f"{x['residual_parent_group_eV']:.1e} | {x['residual_seed_group_eV']:.1e} | "
                  f"{x['a1g_E_norm_eV']:.1e} | {x['egp_traceless_eV']:.1e} | "
                  f"{x['eg_traceless_eV']:.1e} | "
                  f"{' '.join(f'{v:.4f}' for v in x['copies_singular_eV'])} |")
    for key, r in d["runs"].items():
        if key.endswith("_iso") and "atoms" in r:
            print(key, {k: v for k, v in r.items() if k != "atoms"})
            for a, x in r["atoms"].items():
                print("  ", FE[a], {k: (float(f"{v:.3e}") if isinstance(v, float) else
                                       [round(y, 4) for y in v]) for k, v in x.items()})
    print("AFM partner |Fe1(s) - Fe2(1-s)| (eV):",
          {k: f"{v:.1e}" for k, v in d.get("afm_partner_difference_eV", {}).items()})
    for key, r in d["runs"].items():
        if "spreads_A2" in r:
            print(key, "spreads (A^2):", np.round(r["spreads_A2"], 3).tolist())
