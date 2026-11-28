"""Review run B: the cross moment <phi_dn|T_n|phi_up> of the spiral (paired doubling on
h.apply) against the DENSE four-cell supercell in the laboratory frame, with the phase
derived by hand: x_sc(a, j) = exp(-2 pi i q.R_j) x_sp(a).  Then the laboratory spin trace
of the supercell against `pauli` on the spiral, and the axis candidates.
A general cell: two species, atom 1 conical (angle1 60), atom 2 planar at angle2 50."""
import sys, time, math
from pathlib import Path
import numpy as np
W = Path(sys.argv[1]).resolve()
import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
import jax, jax.numpy as jnp
from jax import lax
from defuqumat.io.pwin import parse_pw_input
from defuqumat.kpm.moments import live_mask, spin_moments
from defuqumat.projwfc.projections import atomic_orbitals, calculation_channels
from defuqumat.pseudo import read_upf
from defuqumat.scf.driver import Calculation
from defuqumat.system.builder import build_system
from defuqumat.workflows.nscf import fixed_density_hamiltonians
from defuqumat.workflows.spiral import unfold_spiral_density
T0 = time.time()
def stamp(): return f"[t={time.time()-T0:.0f}s]"
PSEUDO = W / "tests/data/pseudo"; QE = W / "tests/data/qe"
def calc_of(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos)
cut = ("ecutwfc = 25.0, ecutrho = 100.0", "ecutwfc = 6.0, ecutrho = 24.0")
sp_text = (QE / "h2-chain-spiral.in").read_text().replace(*cut).replace(
    "nat = 2, ntyp = 1", "nat = 2, ntyp = 2").replace(
    "angle1(1) = 90.0", "angle1(1) = 60.0\n    starting_magnetization(2) = 0.6\n    angle1(2) = 90.0\n    angle2(2) = 50.0").replace(
    " H  1.008  H.pz-vbc.UPF", " H1  1.008  H.pz-vbc.UPF\n H2  1.008  H.pz-vbc.UPF").replace(
    " H 0.0000000000", " H1 0.0000000000").replace(" H 3.0000000000", " H2 3.0000000000")
sc_text = (QE / "h2-chain-4cell.in").read_text().replace(*cut)
sp, sc = calc_of(sp_text), calc_of(sc_text)
rho = sp.starting_density()
lab = unfold_spiral_density(np.asarray(rho), sp.system.spiral_q, (1, 1, 4), sc.basis.dense.grid)
(hs,) = fixed_density_hamiltonians(sp, rho)
(hc,) = fixed_density_hamiltonians(sc, jnp.asarray(lab))
print(stamp(), "overlap", hs.has_overlap, hc.has_overlap, "resolves", hs.resolves_differences,
      hc.resolves_differences, "sc k", np.asarray(sc.system.kpoints.crystal(sc.system.cell)).tolist(), flush=True)
ws = np.asarray(sp.system.kpoints.weights); nk = len(ws)
# dense spectra of both
def dense(h, nk):
    m = np.asarray(live_mask(h)); out = []
    for ik in range(nk):
        live = m[ik]
        e, v = np.linalg.eigh(np.asarray(h.matrix(ik))[np.ix_(live, live)])
        full = np.zeros((h.ndim, v.shape[1]), complex); full[live] = v
        out.append((e, full))
    return out
ds, dc = dense(hs, nk), dense(hc, 1)
lo = min(min(d[0][0] for d in ds), dc[0][0][0]); hi = max(max(d[0][-1] for d in ds), dc[0][0][-1])
centre, half, N = 0.5 * (lo + hi), 0.52 * (hi - lo), 32
def cheb(e): return np.cos(np.arange(N)[None, :] * np.arccos((e - centre) / half)[:, None])
print(stamp(), f"DOS: 4 sum_k w Tr (dense spiral) vs dense supercell: "
      f"{np.max(np.abs(4*sum(w*cheb(e).sum(0) for (e,_),w in zip(ds,ws)) - cheb(dc[0][0]).sum(0))):.2e} of {len(dc[0][0])}", flush=True)
os_, oc = np.asarray(atomic_orbitals(sp)), np.asarray(atomic_orbitals(sc))   # (nk, ndim, natw)
chs, chc = calculation_channels(sp), calculation_channels(sc)
print(stamp(), "spiral channels", [(c.atom, c.s_z) for c in chs], "supercell", [(c.atom, c.s_z) for c in chc], flush=True)
def col(ch, atom, sz): return next(i for i, c in enumerate(ch) if c.atom == atom and (c.s_z > 0) == (sz > 0))

# --- spiral side: the paired doubling on the route's own apply --------------------
@jax.jit
def families(h, start, ik, centre, half):
    live = live_mask(h)[ik]
    def apply(v): return jnp.where(live, (h.apply(v, ik) - centre * v) / half, 0.0)
    first = apply(start)
    def step(c, _):
        p, cur = c; nxt = 2.0 * apply(cur) - p
        return (cur, nxt), cur
    (_, last), mid = lax.scan(step, (start, first), None, length=N // 2)
    return jnp.concatenate([start[None], mid[1:], last[None]], 0) if False else jnp.concatenate([start[None], mid[1:]], 0), None
def paired(h, orb, weights):
    """diag (r, N) and cross[(i, j)] = <a^j|T_n|a^i>, k-weighted, by the doubling formulas."""
    r = orb.shape[2]; diag = np.zeros((r, N)); cross = np.zeros((r, r, N), complex)
    for ik, w in enumerate(weights):
        start = jnp.asarray(orb[ik].T)
        live = live_mask(h)[ik]
        fam = [start, jnp.where(live, (h.apply(start, ik) - centre * start) / half, 0.0)]
        for _ in range(N // 2 - 1):
            fam.append(2.0 * jnp.where(live, (h.apply(fam[-1], ik) - centre * fam[-1]) / half, 0.0) - fam[-2])
        fam = np.asarray(jnp.stack(fam))                       # (N/2 + 1, r, ndim)
        same = np.einsum("mjg,mig->mji", fam.conj(), fam)      # <a_m^j|a_m^i>
        nxt = np.einsum("mjg,mig->mji", fam[1:].conj(), fam[:-1])  # <a_{m+1}^j|a_m^i>
        c = np.zeros((r, r, N), complex)
        c[..., 0], c[..., 1] = same[0], nxt[0]
        for m in range(1, N // 2):
            c[..., 2 * m] = 2 * same[m] - same[0]
            c[..., 2 * m + 1] = 2 * nxt[m] - nxt[0]
        cross += w * c
    return cross
xs = paired(hs, os_, ws)              # xs[j, i, n] = <phi_j|T_n|phi_i>
# dense reference of the spiral's own cross, to see the doubling formula
xs_ref = np.zeros_like(xs)
for (e, v), w, ik in zip(ds, ws, range(nk)):
    p = os_[ik].conj().T @ v          # <phi|psi>
    xs_ref += w * np.einsum("jb,ib,bn->jin", p, p.conj(), cheb(e))
print(stamp(), f"spiral: paired doubling vs dense, all pairs: {np.max(np.abs(xs - xs_ref)):.2e} of {np.max(np.abs(xs_ref)):.3f}", flush=True)
# --- supercell side: dense only, laboratory frame --------------------------------
e, v = dc[0]
p = oc[0].conj().T @ v
xc = np.einsum("jb,ib,bn->jin", p, p.conj(), cheb(e))
q = np.asarray(sp.system.spiral_q, float)
nat = sp.system.structure.nat
tau = np.asarray(sp.system.structure.positions_crystal(sp.system.cell))
worst = arm = armt = zc = size = 0.0; updn = 0.0
for a in range(nat):
    iu, idn = col(chs, a, +1), col(chs, a, -1)
    x_sp = xs[idn, iu]                # <phi_dn|T_n|phi_up>
    size = max(size, np.max(np.abs(x_sp)))
    updn = max(updn, np.max(np.abs(xs[iu, iu].real - xs[idn, idn].real)))
    for j in range(4):
        A = nat * j + a
        ju, jd = col(chc, A, +1), col(chc, A, -1)
        x_sc = xc[jd, ju]
        ph = np.exp(-2j * np.pi * q[2] * j)
        worst = max(worst, np.max(np.abs(x_sc - ph * x_sp)))
        arm = max(arm, np.max(np.abs(x_sc - np.conj(ph) * x_sp)))
        armt = max(armt, np.max(np.abs(x_sc - ph * np.exp(-2j*np.pi*q @ tau[a]) * x_sp)))
        zc = max(zc, np.max(np.abs(xc[ju, ju] - xs[iu, iu])), np.max(np.abs(xc[jd, jd] - xs[idn, idn])))
print(stamp(), f"cross moment, supercell (dense, lab frame) vs exp(-2 pi i q.R_j) x spiral (doubling): {worst:.2e} of {size:.3f};"
      f" arm exp(+2 pi i q.R_j): {arm:.2e}; arm with an extra exp(-2 pi i q.tau): {armt:.2e}", flush=True)
print(stamp(), f"z columns, every supercell atom vs spiral: {zc:.2e}; max |mu_up - mu_dn| on the spiral (conical atom): {updn:.3e}", flush=True)

# --- the spin trace: laboratory (supercell) against `pauli` on the spiral ---------
key = jax.random.PRNGKey(0)
t = time.time()
lab_spin = np.asarray(spin_moments(hc, centre, half, key, N, 1, kind="exact"))[0].sum(1)   # (3, N)
print(stamp(), f"supercell spin_moments took {time.time()-t:.1f}s", flush=True)
sp_spin = 4 * np.einsum("k,kirn->in", ws, np.asarray(spin_moments(hs, centre, half, key, N, 1, kind="exact")))
for i, n_ in enumerate("xyz"):
    print(stamp(), f"  Tr[sigma_{n_} T_n]: supercell (lab) max {np.max(np.abs(lab_spin[i])):.3e};"
          f" 4 sum_k w pauli on the spiral max {np.max(np.abs(sp_spin[i])):.3e}; difference {np.max(np.abs(lab_spin[i]-sp_spin[i])):.2e}", flush=True)

# --- axis candidates at this density ----------------------------------------------
from math import erf
deg = float(sp.system.degauss); nel = float(sp.nelec)
def f(e, ef): return 0.5 * (1 + np.vectorize(erf)((ef - e) / deg))
a_, b_ = lo, hi
for _ in range(200):
    m_ = 0.5 * (a_ + b_)
    if sum(w * f(e, m_).sum() for (e, _), w in zip(ds, ws)) > nel: b_ = m_
    else: a_ = m_
ef = 0.5 * (a_ + b_)
M = np.zeros((nat, 3))
for (e, v), w, ik in zip(ds, ws, range(nk)):
    p = os_[ik].conj().T @ v; occ = w * f(e, ef)
    for a in range(nat):
        u, d = p[col(chs, a, +1)], p[col(chs, a, -1)]
        plus = 2 * np.exp(2j * np.pi * q @ tau[a]) * np.sum(occ * u.conj() * d)
        M[a] += [plus.real, plus.imag, np.sum(occ * (abs(u) ** 2 - abs(d) ** 2))]
charge, sphere = sp.site_moments(rho)
sphere = np.asarray(sphere)
print(stamp(), "E_F", round(ef, 5), "degauss", deg, "nelec", nel)
for a in range(nat):
    la, sa = M[a] / np.linalg.norm(M[a]), sphere[a] / np.linalg.norm(sphere[a])
    print(stamp(), f"  atom {a+1}: Loewdin moment (turned by q.tau) {np.round(M[a],4).tolist()} |M| {np.linalg.norm(M[a]):.4f};"
          f" sphere moment of the density {np.round(sphere[a],4).tolist()};"
          f" angle between the two directions {math.degrees(math.acos(np.clip(la @ sa, -1, 1))):.2f} deg", flush=True)
# --- how many moments the occupation function needs --------------------------------
from numpy.polynomial import chebyshev as C
def count(fun, tol, nmax=40000):
    xs_ = np.cos(np.pi * (np.arange(nmax) + 0.5) / nmax)
    c = C.chebfit(xs_, fun(xs_), nmax - 1) if False else None
    vals = fun(xs_)
    co = np.real(np.fft.fft(np.concatenate([vals, vals[::-1]]) * 1.0))  # placeholder
    return None
def cheb_coeffs(fun, n):
    k = np.arange(n); x = np.cos(np.pi * (k + 0.5) / n); y = fun(x)
    from scipy.fft import dct
    return dct(y, type=2) / n
from scipy.special import erfc
for ratio in (33.5, 130.0, 1300.0):      # half / degauss
    s = 1.0 / ratio; n = int(40 * ratio) + 64
    c = np.abs(cheb_coeffs(lambda x: 0.5 * erfc((x - 0.1) / s), n)); c0 = c[0] / 2
    def last(tol): return int(np.max(np.nonzero(c > tol * c0)[0])) + 1
    cfd = np.abs(cheb_coeffs(lambda x: 1.0 / (1.0 + np.exp(np.clip((x - 0.1) / s, -700, 700))), n))
    def lastfd(tol): return int(np.max(np.nonzero(cfd > tol * cfd[0] / 2)[0])) + 1
    print(stamp(), f"  half/degauss {ratio}: N(gaussian f, 1e-12) {last(1e-12)}, N(1e-6) {last(1e-6)}, N(1e-4) {last(1e-4)};"
          f" Fermi-Dirac 1e-12 {lastfd(1e-12)}, 1e-4 {lastfd(1e-4)}", flush=True)
from defuqumat.kpm.kernels import get_kernel, moment_count
print(stamp(), "moment_count(jackson, 0.01 Ry, half 13, x 0):", moment_count(get_kernel("jackson"), 0.01, 13.0, 0.0),
      " at half 3.35, 0.01:", moment_count(get_kernel("jackson"), 0.01, 3.35, 0.0))
print(stamp(), "DONE")
