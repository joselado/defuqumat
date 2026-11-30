"""The table of Stage 7a from runs/*.json (no SCF, no defuqumat import)."""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for path in sorted(glob.glob(os.path.join(HERE, "runs", "*.json"))):
    r = json.load(open(path))
    rows.append((os.path.basename(path)[:-5], r))

ref = {}
for name, r in rows:
    key = (r["kmesh"], tuple(r["cutoffs_Ry"]))
    if r["label"] == "a1g" and r["axis"] == "111" and not name.endswith("_restart"):
        ref[key] = r["energy_Ry"]

print("| run | E (Ry) | E - E(a1g, [111]) (mRy) | it | conv | gap (eV) | Fe1 S.n | Fe1 L.n "
      "| Fe1 L | <L.S> | tau(eg') minority Fe1 | tau Fe2 | fillings Fe1 min (eg', eg, a1g) "
      "| ns distance from start | wall (s) | RSS (MB) |")
print("|" + "---|" * 16)
for name, r in rows:
    key = (r["kmesh"], tuple(r["cutoffs_Ry"]))
    de = (r["energy_Ry"] - ref[key]) * 1e3 if key in ref else float("nan")
    a1, a2 = r["atoms"]["2"], r["atoms"]["3"]
    tau1 = ", ".join(f"{x:+.3f}" for x in a1["minority"]["tau_egp"])
    tau2 = ", ".join(f"{x:+.3f}" for x in a2["minority"]["tau_egp"])
    lv = ", ".join(f"{x:+.3f}" for x in a1["L"])
    fill = ", ".join(f"{x:.3f}" for x in a1["minority"]["fillings"])
    dist = r["ns_distance_from_start"]
    print(f"| {name} | {r['energy_Ry']:.9f} | {de:+.3f} | {r['iterations']} | "
          f"{'yes' if r['converged'] else 'no (%.1e)' % r['accuracy']} | "
          f"{r['gap']['gap_eV']:.3f} | {a1['S_along_own_axis']:+.3f} | "
          f"{a1['L_along_own_axis']:+.3f} | ({lv}) | {a1['LdotS']:+.3f} / {a2['LdotS']:+.3f} | "
          f"({tau1}) | ({tau2}) | ({fill}) | {dist.get('2', 0):.3f} / {dist.get('3', 0):.3f} | "
          f"{r['wall_s']:.0f} | {r['peak_rss_MB']:.0f} |")
print()
for name, r in rows:
    a1 = r["atoms"]["2"]
    print(name, "Fe1 Lz from ns", round(a1["L"][2], 6), "from w(101)", a1["Lz_from_tensor_moment"],
          "L imag", a1["L_imag_max"], "a1g-eg' block", a1["minority"]["a1g_egp_block"],
          "ns eig top", [round(x, 3) for x in sorted(a1["ns_eigenvalues"])[-7:]])
