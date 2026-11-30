"""Stage 1.0: print the table of the four runs from the saved JSON (no SCF).
Usage: run_table.py <kmesh>"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
k = sys.argv[1] if len(sys.argv) > 1 else "2"
ref = None
for l in "abcd":
    p = f"{HERE}/four_k{k}_{l}.json"
    if not os.path.exists(p):
        continue
    r = json.load(open(p))
    if "error" in r:
        print(l, r["error"]); continue
    if ref is None:
        ref = r["energy_Ry"]
    ev = r["ns_eigenvalues"]
    a0 = list(ev)[0]
    t = r["trigonal"][0]
    blk = np.array(t["minority_trigonal"])
    print(f"{l} | {r['label']} | E {r['energy_Ry']:.6f} | it {r['iterations']} conv {r['converged']} | "
          f"nk {r['nk']} | gap {r['gap']['gap_eV']:.3f} eV count-gap {r['gap']['count_gap_eV']:.3f} frac {r['gap']['n_fractional_occupations']} | "
          f"res {r['group_residual'][0]:.2e} {r['group_residual'][1]:.2e} | dist seed {np.round(r.get('dist_from_seed', []), 3).tolist()}")
    print(f"   Fe atom {a0}: majority {np.round(ev[a0][0], 4).tolist()}  minority {np.round(ev[a0][1], 4).tolist()}")
    print(f"   minority trigonal diag {np.round(np.diag(blk), 4).tolist()} |a1g-E| {t['norm_block_a1g_E']:.4f} "
          f"|eg'-eg| {t['norm_block_egp_eg']:.4f} eg'eg block {np.round(blk[1:3, 3:5], 4).tolist()} "
          f"a1g-E row {np.round(blk[0, 1:], 4).tolist()} top {np.round(t['top_minority_in_trigonal'], 4).tolist()} "
          f"overlap seed {t.get('overlap_top_with_seed')}")
    d = blk[1:3, 1:3]
    print(f"   eg' doublet tau: tau_z {d[0,0]-d[1,1]:+.4f} tau_x {2*d[0,1]:+.4f}, filling {d[0,0]+d[1,1]:.4f};"
          f" wall {r.get('wall_s', 0):.0f} s")
