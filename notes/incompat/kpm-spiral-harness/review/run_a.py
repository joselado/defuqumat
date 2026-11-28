"""Review run A: the Chebyshev engine on the spiral's doubled layout against a
Hamiltonian built by hand (own G enumeration at k +- q/2, own kinetic term, own
V_ab(G - G') gather by Miller index).  Shares with the route only h.potential."""
import sys, time, itertools
from pathlib import Path
import numpy as np
W = Path(sys.argv[1]).resolve()
import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
import jax, jax.numpy as jnp
from defuqumat.io.pwin import parse_pw_input
from defuqumat.kpm.moments import chebyshev_moments, live_mask
from defuqumat.pseudo import read_upf
from defuqumat.scf.driver import Calculation
from defuqumat.system.builder import build_system
from defuqumat.workflows.nscf import fixed_density_hamiltonians
T0 = time.time()
def stamp(): return f"[t={time.time()-T0:.0f}s]"
PSEUDO = W / "tests/data/pseudo"; QE = W / "tests/data/qe"

def calc_of(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos)

base = (QE / "h2-chain-spiral.in").read_text().replace(
    "ecutwfc = 25.0, ecutrho = 100.0", "ecutwfc = 6.0, ecutrho = 24.0")
two = base.replace("nat = 2, ntyp = 1", "nat = 2, ntyp = 2").replace(
    "angle1(1) = 90.0", "angle1(1) = 90.0\n    starting_magnetization(2) = 0.6\n    angle1(2) = 90.0\n    angle2(2) = 50.0").replace(
    " H  1.008  H.pz-vbc.UPF", " H1  1.008  H.pz-vbc.UPF\n H2  1.008  H.pz-vbc.UPF").replace(
    " H 0.0000000000", " H1 0.0000000000").replace(" H 3.0000000000", " H2 3.0000000000")

def hand(calc, h, exchange=False, same=False):
    """[(eigenvalues, n_live)] per k from a matrix built by hand."""
    cell = calc.system.cell
    bg = np.asarray(cell.bg_2pi_alat)            # rows b_i in 2 pi / alat
    at = np.asarray(cell.at) / cell.alat
    assert np.allclose(at @ bg.T, np.eye(3), atol=1e-10), at @ bg.T
    tpiba2 = float(cell.tpiba) ** 2
    ecut = float(calc.system.ecutwfc)
    q = np.asarray(calc.system.spiral_q, float) @ bg
    V = np.asarray(h.potential)                   # (4, n1, n2, n3), turned frame
    n = V.shape[1:]
    Vg = np.fft.fftn(V, axes=(1, 2, 3)) / np.prod(n)
    rng = [range(-(m // 2) - 1, m // 2 + 2) for m in n]
    allm = np.array(list(itertools.product(*rng)))
    allg = allm @ bg
    out = []
    for k in np.asarray(calc.system.kpoints.coords):
        ku, kd = k + 0.5 * q, k - 0.5 * q
        if exchange: ku, kd = kd, ku
        if same: kd = ku
        sph = []
        for kk in (ku, kd):
            t = tpiba2 * np.sum((kk + allg) ** 2, axis=1)
            keep = t <= ecut
            sph.append((allm[keep], t[keep]))
        def block(a, b, comp):
            d = sph[a][0][:, None, :] - sph[b][0][None, :, :]
            return comp[d[..., 0] % n[0], d[..., 1] % n[1], d[..., 2] % n[2]]
        v0, mx, my, mz = Vg
        uu = block(0, 0, v0 + mz) + np.diag(sph[0][1])
        dd = block(1, 1, v0 - mz) + np.diag(sph[1][1])
        ud = block(0, 1, mx - 1j * my)
        du = block(1, 0, mx + 1j * my)
        H = np.block([[uu, ud], [du, dd]])
        assert np.max(np.abs(H - H.conj().T)) < 1e-12
        out.append((np.linalg.eigvalsh(H), H.shape[0]))
    return out

def cheb_sum(spec, w, centre, half, N):
    tot = np.zeros(N)
    for (e, _), wk in zip(spec, w):
        x = (e - centre) / half
        assert np.all(np.abs(x) < 1)
        tot += wk * np.cos(np.arange(N)[None, :] * np.arccos(x)[:, None]).sum(0)
    return tot

for label, text in (("planar one species", base), ("two species, angle2 0 and 50", two)):
    try:
        calc = calc_of(text)
    except Exception as exc:
        print(stamp(), label, "BUILD FAILED", type(exc).__name__, str(exc)[:300]); continue
    assert calc.spiral
    rho = calc.starting_density()
    (h,) = fixed_density_hamiltonians(calc, rho)
    w = np.asarray(calc.system.kpoints.weights)
    mask = np.asarray(live_mask(h))
    print(stamp(), label, "| type", type(h).__name__, "resolves_differences", h.resolves_differences,
          "has_overlap", h.has_overlap, "nkb", h.projectors.nkb, "grid", h.grid,
          "potential", h.potential.shape, "max|B'_y|", float(np.max(np.abs(np.asarray(h.potential)[2]))),
          "max|B'_x|", float(np.max(np.abs(np.asarray(h.potential)[1]))), flush=True)
    spec = hand(calc, h)
    print(stamp(), " live by hand", [s[1] for s in spec], "engine mask", mask.sum(1).tolist(), flush=True)
    lo = min(s[0][0] for s in spec); hi = max(s[0][-1] for s in spec)
    centre, half, N = 0.5 * (lo + hi), 0.52 * (hi - lo), 40
    t = time.time()
    raw = np.asarray(chebyshev_moments(h, centre, half, jax.random.PRNGKey(0), N // 2 - 1, 1,
                                       kind="exact", k_batch=None))   # (nk, ndim, N)
    t1 = time.time() - t
    t = time.time()
    raw2 = np.asarray(chebyshev_moments(h, centre, half, jax.random.PRNGKey(0), N // 2 - 1, 1,
                                        kind="exact", k_batch=None))
    t2 = time.time() - t
    eng = np.einsum("k,krn->n", w, raw)
    ref = cheb_sum(spec, w, centre, half, N)
    print(stamp(), f" engine exact DOS moments vs hand-built H: {np.max(np.abs(eng-ref)):.2e} of mu_0 {ref[0]:.1f}"
          f"  (first call {t1:.1f}s, second {t2:.2f}s)", flush=True)
    for name, kw in (("spheres exchanged (= -q at the same m')", dict(exchange=True)),
                     ("both components at k+q/2", dict(same=True))):
        s2 = hand(calc, h, **kw)
        lo2 = min(s[0][0] for s in s2); hi2 = max(s[0][-1] for s in s2)
        if lo2 < centre - half or hi2 > centre + half:
            print(stamp(), "  arm", name, "spectrum leaves the interval", lo2, hi2); continue
        arm = cheb_sum(s2, w, centre, half, N)
        print(stamp(), f"  arm, hand-built with {name}: misses the engine by {np.max(np.abs(eng-arm)):.2e}"
              f" (live {[s[1] for s in s2]})", flush=True)
print(stamp(), "DONE")
