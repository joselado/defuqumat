"""Stage 5 probe, not a method of the library: the exchange of FeO (a1g, AF, 4x4x4) when the
spin splitting between atoms turns with the atoms it touches.

The first pass turns the onsite block Delta_a only. Here atom a turns the share
Delta_a^ext = (P_a S + S P_a)/2 of the whole splitting S = H_up - H_dn (every R), P_a the
projector on its functions, so that the shares of all atoms add up to S and a rigid turn of
all of them is free (the closure is then exact over the atoms, with no part between them).
Between Bloch states, <k| Delta_a^ext |k+q> = (P_a S(k+q) + S(k) P_a)/2. With the Fe atoms
as the sites the O shares stay along z. The question is whether J'_12(0), the energy
difference per Fe of the two orders, moves from the first pass (114 meV) towards the chi0
route (77 meV) and the energies (68.6 meV).

Writes vertex_b_af_k4.json beside itself.
"""
import numpy as np

from feo5 import HERE, RECIPE_OPTIONS, dump, projections, seeded
from defuqumat.units import RY_TO_EV
from defuqumat.wannier.exchange import _keys, _pair_kernel, real_space

mev = RY_TO_EV * 1e3
calc, seed = seeded((4, 4, 4), state="b", order="af")
scf = calc.get_scf(starting_ns=seed, max_iterations=300)
ef = float(scf.fermi_energy) * RY_TO_EV
r = calc.get_exchange(18, projections(True), num_bands=24, dis_win=(ef - 15.0, None),
                      dis_froz=(ef - 15.0, ef + 2.0), engine_options=dict(RECIPE_OPTIONS))
model = r.model
cu, cd = model.eigenvectors
eu, ed = model.eigenvalues
fu, fd = model.occupations
nk, nw, _ = cu.shape
h = [np.einsum("kin,kn,kjn->kij", c, e, c.conj()) for c, e in ((cu, eu), (cd, ed))]
split = h[0] - h[1]
div = np.asarray(model.divisions)
kgrid = model.kgrid
index = np.empty(int(np.prod(div)), dtype=np.int64)
index[_keys(kgrid, div)] = np.arange(nk)
projector = []
for b in model.blocks:
    p = np.zeros(nw)
    p[b] = 1.0
    projector.append(p)
ns = len(model.blocks)
x = np.zeros((nk, ns, ns), dtype=complex)
x_first = np.zeros((nk, ns, ns), dtype=complex)
for iq in range(nk):
    kq = index[_keys((kgrid + kgrid[iq]) % div, div)]
    f = _pair_kernel(eu, ed[kq], fu, fd[kq], model.fermi_energy, model.degauss, model.ngauss)
    t = []
    t1 = []
    for p, b, d in zip(projector, model.blocks, model.deltas):
        op = 0.5 * (p[None, :, None] * split[kq] + split * p[None, None, :])
        t.append(np.einsum("kin,kij,kjm->knm", cu.conj(), op, cd[kq]))
        t1.append(np.einsum("kin,ij,kjm->knm", cu[:, b, :].conj(), d, cd[kq][:, b, :]))
    for a in range(ns):
        for b_ in range(ns):
            x[iq, a, b_] = -0.5 / nk * np.sum(f * t[a] * np.conj(t[b_]))
            x_first[iq, a, b_] = -0.5 / nk * np.sum(f * t1[a] * np.conj(t1[b_]))
s = r.signs
rho = (np.einsum("kin,kn,kjn->kij", cu, fu, cu.conj())
       - np.einsum("kin,kn,kjn->kij", cd, fd, cd.conj()))
m_ext = np.array([0.5 * np.einsum("kij,kji->", 0.5 * (p[None, :, None] * split + split * p[None, None, :]),
                                  rho).real / nk for p in projector])
site = {"first_pass": model.site_energy, "shared": m_ext}
out = {}
for name, xx in (("first_pass", x_first), ("shared", x)):
    jr = np.einsum("a,b,rab->rab", s, s, real_space(xx, model.qgrid, model.divisions)).real
    origin = 0
    jq0 = np.einsum("a,b,ab->ab", s, s, xx[origin]).real
    self_term = np.diag(jr[origin]).copy()
    j2_cell = [tuple(g) for g in model.qgrid].index((2, 0, 0))
    out[name] = {"Jprime_12_q0_meV": jq0[0, 1] * mev,
                 "Jprime_11_q0_meV": (jq0[0, 0] - self_term[0]) * mev,
                 "J2_bond_meV": jr[j2_cell, 0, 1] * mev,
                 "site_energy_meV": site[name] * mev,
                 "single_site_meV": float((-site[name][0] - self_term[0]) * mev),
                 "sum_J_s_s_meV": float(s[0] * ((jq0[0] - np.diag(self_term)[0]) @ s) * mev)}
    print(name, out[name], flush=True)
dump(f"{HERE}/vertex_b_af_k4.json", out)
print("done", flush=True)
