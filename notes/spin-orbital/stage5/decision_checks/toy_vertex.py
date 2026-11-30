"""Check for DECISION.md (2026-11-30), NumPy and SciPy only, a few seconds.

Toy of the vertex question: a ring Fe-O-Fe-O..., one d per Fe and one p per O, antiferromagnetic.

Truth: in the orthonormal "atomic" basis the spin splitting S = H_up - H_dn is onsite on d only, so
the onsite vertex is exact there and the sum rule closes on the Fe sites. The "Wannier" basis is a
spin-independent rotation exp(eps K) that mixes each d with its two neighbouring p (tails). In it S
has d-p elements (first order in eps), p-p and d-d' elements (second order). We compare the vertices:
  exact   R^T (P_a S P_a) R                (the truth, basis independent)
  onsite  P_a S^W P_a                      (the first pass)
  half    (P_a S^W + S^W P_a)/2            (the probe of run_vertex.py)
  bond    every element of S^W with one index on Fe a wholly to a if the partner is O, half if Fe
Printed in 1e-3 of the energy unit (meV for parameters in eV): J'_12(0), the first Fe-Fe bond, the
one-block curvature -M_a - X_aa(R=0), sum_j J_ij s_i s_j, and X between the vertex and the part of S
that no Fe turns. The identity is one-block = sum_j J s s + unturned.
"""
import sys
import numpy as np
from scipy.linalg import expm


def build(ncell, ed, ep, t, delta, tpp=0.0):
    n = 4 * ncell                      # orbitals: Fe1, O1, Fe2, O2 per cell, in ring order
    h0 = np.zeros((n, n))
    kind = np.array(["d", "p"] * (2 * ncell))
    for i in range(n):
        h0[i, i] = ed if kind[i] == "d" else ep
        j = (i + 1) % n
        sign = 1.0 if kind[i] == "d" else -1.0      # p is odd: d-p to the right +t, p-d to the right -t
        h0[i, j] = h0[j, i] = sign * t
        if kind[i] == "p" and tpp:
            j2 = (i + 2) % n
            h0[i, j2] = h0[j2, i] = tpp
    fe = np.arange(0, n, 2)
    s = np.where((fe // 2) % 2 == 0, 1.0, -1.0)     # moment signs: Fe1 up, Fe2 down
    split = np.zeros((n, n))
    split[fe, fe] = -delta * s                      # H_up - H_dn: the majority level is lower
    return h0, split, fe, s, kind


def rotation(n, kind, eps):
    k = np.zeros((n, n))
    for i in range(n):
        j = (i + 1) % n
        sign = 1.0 if kind[i] == "d" else -1.0
        # generator with the pattern (and parity) of the d-p hopping
        if kind[i] == "d":
            k[i, j] += sign
            k[j, i] -= sign
        else:
            k[j, i] += sign
            k[i, j] -= sign
    return expm(eps * k)


def response(hu, hd, nocc):
    eu, cu = np.linalg.eigh(hu)
    ed_, cd = np.linalg.eigh(hd)
    fu = (np.arange(len(eu)) < nocc).astype(float)
    fd = (np.arange(len(ed_)) < nocc).astype(float)
    de = eu[:, None] - ed_[None, :]
    f = (fu[:, None] - fd[None, :]) / np.where(np.abs(de) < 1e-10, 1.0, de)
    f = np.where(np.abs(de) < 1e-10, 0.0, f)
    rho = (cu * fu) @ cu.T - (cd * fd) @ cd.T
    gap = min(eu[nocc], ed_[nocc]) - max(eu[nocc - 1], ed_[nocc - 1])

    def x(va, vb):
        ta = cu.T @ va @ cd
        tb = cu.T @ vb @ cd
        return -0.5 * np.sum(f * ta * tb)
    return x, rho, gap


def vertices(sw, fe, kind, rule, r=None, split=None):
    n = len(kind)
    out = []
    for a in fe:
        v = np.zeros((n, n))
        if rule == "exact":
            p = np.zeros((n, n)); p[a, a] = split[a, a]
            v = r.T @ p @ r
        else:
            v[a, a] = sw[a, a]
            if rule != "onsite":
                for j in range(n):
                    if j == a:
                        continue
                    w = 0.5 if (rule == "half" or kind[j] == "d") else 1.0
                    v[a, j] = w * sw[a, j]
                    v[j, a] = w * sw[j, a]
        out.append(v)
    return out


def run(ncell=24, ed=0.0, ep=-3.0, t=1.2, delta=8.0, eps=0.04, tpp=0.0, verbose=True):
    h0, split, fe, s, kind = build(ncell, ed, ep, t, delta, tpp)
    n = len(kind)
    r = rotation(n, kind, eps)
    hu = r.T @ (h0 + 0.5 * split) @ r
    hd = r.T @ (h0 - 0.5 * split) @ r
    sw = hu - hd
    nocc = 3 * ncell                       # per channel: the two p and the majority d of each cell
    x, rho, gap = response(hu, hd, nocc)
    res = {}
    for rule in ("exact", "onsite", "half", "bond"):
        v = vertices(sw, fe, kind, rule, r, split)
        a = 0
        row = np.array([x(v[a], vb) for vb in v])              # X between Fe 0 and every Fe
        m = 0.5 * np.sum(v[a] * rho)                           # M_a = Tr[V_a rho_spin]/2
        j = s[a] * s * row
        jp12 = np.sum(j[s != s[a]])                            # J'_12(0): the other sublattice
        jp11 = np.sum(j[s == s[a]]) - j[a]
        rest = sw - sum(v)                                     # what no Fe turns
        between = x(v[a], rest)
        res[rule] = dict(Jp12=jp12, Jp11=jp11, J_nn=j[1], J_3=j[3], single=-m - row[a],
                         bonds=float(np.sum(row) - row[a]), between=between,
                         minus_M=-m)
    if verbose:
        print(f"eps={eps:+.3f} delta={delta} ep={ep} t={t} tpp={tpp} gap={gap:.3f} "
              f"|S_dp|={abs(sw[0,1]):.4f} S_pp={sw[1,1]:+.5f} S_pp'={sw[1,3]:+.5f}")
        for rule, d in res.items():
            print(f"  {rule:7s} J'12={d['Jp12']*1e3:9.3f}  J_nn={d['J_nn']*1e3:9.3f}  J_3={d['J_3']*1e3:8.3f} "
                  f"J'11={d['Jp11']*1e3:8.3f}  one-block={d['single']*1e3:9.3f}  sum_j J s s={d['bonds']*1e3:9.3f}  "
                  f"unturned={d['between']*1e3:9.3f}")
        lin = 2 * res["half"]["Jp12"] - res["onsite"]["Jp12"]
        print(f"  linear extrapolation 2*half - onsite: J'12={lin*1e3:9.3f}")
    return res


if __name__ == "__main__":
    for eps in (0.04, -0.04, 0.08, -0.08):
        run(eps=eps)
    print("--- other parameters, eps = +-0.04")
    for kw in (dict(delta=6.0, ep=-2.0), dict(delta=8.0, ep=-5.0), dict(delta=10.0, ep=-3.0, t=1.5),
               dict(delta=8.0, ep=-3.0, tpp=0.3), dict(delta=4.0, ep=-6.0, t=1.0)):
        for eps in (0.04, -0.04):
            run(eps=eps, **kw)
    print("--- size check")
    run(ncell=48, eps=-0.04)
