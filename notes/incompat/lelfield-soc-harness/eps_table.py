"""epsilon_zz from (el_pol(E) - el_pol(-E))/2E against the Sternheimer route, from dq.py's JSON files.

    $PY1 notes/incompat/lelfield-soc-harness/eps_table.py

eps = 1 + 4 pi chi/Omega with chi = d el_pol/dE: el_pol is sqrt(2) times the dipole in
e bohr and the field sqrt(2) times the field in Hartree units, so the two factors cancel.
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(name):
    path = HERE / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def chis(fields):
    out = {}
    for key, value in fields.items():
        if not key.startswith("+") or float(key) == 0.0:
            continue
        e = float(key)
        minus = fields[f"{-e:+.6f}"]
        out[e] = (value["el_pol"] - minus["el_pol"]) / (2.0 * e)
    return out


def eps(chi, volume):
    return 1.0 + 4.0 * np.pi * chi / volume


print("The 2x2 x nppstr mesh (the pw.x cell)")
f4 = load("dq-fields4")
e3 = load("dq-fields4-e3")
merged = {**f4, **{k: v for k, v in e3.items() if k.startswith(("+", "-"))}}
c = chis(merged)
volume = f4["volume"]
for e in sorted(c, reverse=True):
    print(f"  N = 4, E = {e:.5f}: chi = {c[e]:.5f}, eps_zz = {eps(c[e], volume):.6f}")
es = sorted(c, reverse=True)
d1, d2 = c[es[0]] - c[es[1]], c[es[1]] - c[es[2]]
print(f"  chi(E) - chi(E/2): {d1:.5f} then {d2:.5f}, ratio {d1 / d2:.3f} (E^2 gives 4)")
chi0 = c[es[2]] - d2 / 3.0
stern4 = np.asarray(load("dq-stern4")["epsilon"])[2, 2]
print(f"  E -> 0 (Richardson): chi = {chi0:.5f}, eps_zz = {eps(chi0, volume):.6f}; "
      f"Sternheimer {stern4:.6f}; gap {stern4 - eps(chi0, volume):.4f}")
f8, s8 = load("dq-fields8"), load("dq-stern8")
if f8 and s8:
    c8 = chis(f8)
    e8 = max(c8)
    st8 = np.asarray(s8["epsilon"])[2, 2]
    print(f"  N = 8, E = {e8:.5f}: eps_zz = {eps(c8[e8], volume):.6f}; Sternheimer {st8:.6f}; "
          f"gap {st8 - eps(c8[e8], volume):.4f}")

print("The kx = ky = 0 column, 1x1 x N (a different crystal: one transverse point)")
rows = []
for n in (4, 8, 12, 16):
    f, s = load(f"dq-col-f{n}"), load(f"dq-col-s{n}")
    if not (f and s):
        continue
    c = chis(f)
    hi, lo = max(c), min(c)
    # The field step is at the el_pol noise here (it changes sign between N), so no
    # Richardson step in E: chi at the larger field, the difference quoted as a bound.
    e_ff = eps(c[hi], f["volume"])
    e_st = np.asarray(s["epsilon"])[2, 2]
    rows.append((n, e_ff, e_st))
    print(f"  N = {n:2d}: eps_zz(E={hi}) - eps_zz(E={lo}) = "
          f"{eps(c[hi], f['volume']) - eps(c[lo], f['volume']):+.1e}; "
          f"finite field (E = {hi}) {e_ff:.6f}, Sternheimer {e_st:.6f}, gap {e_st - e_ff:.5f} "
          f"({(e_st - e_ff) / e_st:.2%}), gap N^2 {(e_st - e_ff) * n * n:.3f}")
for (n1, a1, b1), (n2, a2, b2) in zip(rows, rows[1:]):
    g1, g2 = b1 - a1, b2 - a2
    print(f"  gap({n1})/gap({n2}) = {g1 / g2:.3f}, local exponent {np.log(g1 / g2) / np.log(n2 / n1):.2f}")
