"""Check for DECISION.md (2026-11-30): the placement of S(k+q) and S(k) in the bond vertex.

The ring of toy_vertex.py in Bloch form, with the conventions of defuqumat/wannier/exchange.py:
H(k)_ij = sum_R exp(i k R) H[(i,0),(j,R)], T^a = c_up(k)^+ V_a(k, k+q) c_dn(k+q),
X_ab(q) = -(1/2N) sum_k sum_nm F T^a conj(T^b), X_ab(R) = (1/N) sum_q exp(-i q R) X_ab(q), which couples
site a of the home cell to site b of the cell R. Against the real-space sum of toy_vertex.py for the
two first Fe-Fe bonds of Fe1 (Fe2 of the home cell and Fe2 of the cell -1), made different by a
shift of 0.6 on every second O, and for the first Fe1-Fe1 pair.
  A: V_a(k, k+q) = P_a S(k+q) W + W S(k) P_a     (the note)
  B: V_a(k, k+q) = P_a S(k) W + W S(k+q) P_a     (the other placement)
"""
import numpy as np
from toy_vertex import build, rotation, response, vertices

ncell, eps = 12, -0.04
h0, split, fe, s, kind = build(ncell, 0.0, -3.0, 1.2, 8.0)
n = len(kind)
h0[np.arange(3, n, 4), np.arange(3, n, 4)] -= 0.6     # the two O differ, so the two first bonds differ
r = rotation(n, kind, eps)
hu = r.T @ (h0 + 0.5 * split) @ r
hd = r.T @ (h0 - 0.5 * split) @ r
sw = hu - hd
x, rho, gap = response(hu, hd, 3 * ncell)
real = {}
for rule in ("onsite", "bond"):
    v = vertices(sw, fe, kind, rule, r, split)
    # Fe1 of cell 0 is orbital 0; Fe2 of cell 0 is orbital 2 (fe index 1); Fe2 of cell -1 is fe index -1
    real[rule] = (x(v[0], v[1]), x(v[0], v[-1]), x(v[0], v[2]))

ks = 2 * np.pi * np.arange(ncell) / ncell
def bloch(h):
    out = np.zeros((ncell, 4, 4), complex)
    for ik, k in enumerate(ks):
        for cell in range(ncell):
            rr = cell if cell <= ncell // 2 else cell - ncell
            out[ik] += np.exp(1j * k * rr) * h[0:4, 4 * cell:4 * cell + 4]
    return out
hku, hkd = bloch(hu), bloch(hd)
sk = hku - hkd
eu, cu = np.linalg.eigh(hku)
ed, cd = np.linalg.eigh(hkd)
nocc = 3
sites = (0, 2)                                   # Fe1, Fe2 in the cell
w = np.array([0.5, 1.0, 0.5, 1.0])               # 1/2 on site functions, 1 on ligand functions
def xq(rule, placement):
    out = np.zeros((ncell, 2, 2), complex)
    for iq in range(ncell):
        for ik in range(ncell):
            ikq = (ik + iq) % ncell
            de = eu[ik][:, None] - ed[ikq][None, :]
            df = (np.arange(4) < nocc)[:, None].astype(float) - (np.arange(4) < nocc)[None, :]
            f = np.where(np.abs(de) < 1e-10, 0.0, df / np.where(np.abs(de) < 1e-10, 1.0, de))
            t = []
            for a in sites:
                p = np.zeros(4); p[a] = 1.0
                if rule == "onsite":
                    v = np.zeros((4, 4), complex); v[a, a] = sk.mean(axis=0)[a, a]
                else:
                    left, right = (sk[ikq], sk[ik]) if placement == "A" else (sk[ik], sk[ikq])
                    v = p[:, None] * left * w[None, :] + w[:, None] * right * p[None, :]
                t.append(cu[ik].conj().T @ v @ cd[ikq])
            for a in range(2):
                for b in range(2):
                    out[iq, a, b] += -0.5 / ncell * np.sum(f * t[a] * np.conj(t[b]))
    return out
def xr(xq_, cell):
    return np.sum(np.exp(-1j * ks * cell) * xq_[:, 0, 1]).real / ncell, np.sum(np.exp(-1j * ks * cell) * xq_[:, 0, 0]).real / ncell
print(f"gap {gap:.3f}; X in 1e-3 of the energy unit; pairs Fe1(0)-Fe2(0), Fe1(0)-Fe2(-1), Fe1(0)-Fe1(1)")
for rule, placements in (("onsite", ("A",)), ("bond", ("A", "B"))):
    print(rule, "real space      ", " ".join(f"{1e3 * v:12.6f}" for v in real[rule]))
    for pl in placements:
        q_ = xq(rule, pl)
        vals = (xr(q_, 0)[0], xr(q_, -1)[0], xr(q_, 1)[1])
        print(rule, f"Bloch, placement {pl}", " ".join(f"{1e3 * v:12.6f}" for v in vals),
              "  max difference", f"{1e3 * max(abs(a - b) for a, b in zip(vals, real[rule])):.2e}")
