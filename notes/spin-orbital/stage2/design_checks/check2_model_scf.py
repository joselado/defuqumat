"""Stage 2 design, check 2: the slope identity and the energy assembly on a model SCF.

A small model with the layout of the code and none of its plane-wave machinery: one
correlated d shell and four bath orbitals, two spin channels, six "k-points" in pairs
k, -k with H0(-k) = conj(H0(k)), fixed integer fillings. The Hubbard energy and its
potential are the package's (hubbard_energy, hubbard_potential, Dudarev U = 0.3 Ry); the
penalty is the proposed collinear form, with its gradient added to the collinear
potential. Inside the loop both are written in numpy (the eager jax.grad is slow in a
loop of thousands of steps); section 0 checks the numpy forms against the package and
against jax.grad. ns is built as occupation_matrix builds it: conj(p_a) p_c, then .real.
The total is assembled as run_scf assembles it: eband + deband + eth, with
deband = -sum(ns_out * v_ns) and eth = hubbard_energy(ns_out), no penalty energy.

What it checks: (1) that total is Tr(H0 P) + E_U, the energy without the penalty;
(2) dE = -lambda tau_perp e_perp . dtau between neighbouring constrained states, with tau
measured, and what the same comparison gives against the targets; (3) the miss against
lambda; (4) the iterations of plain linear mixing against lambda.

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage2/design_checks/check2_model_scf.py
"""
import functools
import os

import numpy as np
import jax
import jax.numpy as jnp

import defuqumat
print("defuqumat from", defuqumat.__file__)

from defuqumat.hubbard.energy import hubbard_energy, hubbard_potential
from defuqumat.hubbard.orbitals import OrbitalBasis
from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system

print = functools.partial(print, flush=True)
np.set_printoptions(precision=6, suppress=True, linewidth=170)
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
W, NB = 5, 4
rng = np.random.default_rng(3)

# the FeO vectors, so that the doublet is the one of the stage
feo = build_system(parse_pw_input(open(os.path.join(ROOT, "docs/figures/dft-plus-u_feo/feo.in")).read()))
X = np.diag([1.0, 0, 0, 1.0, 0])
basis = OrbitalBasis.build(feo, {2: 2, 3: 2}, {2: X, 3: X})
(a, b), (e1, e2), u = basis.vectors[3][0].T, basis.vectors[3][1].T, basis.vectors[3][2][:, 0]
GZ, GX = np.outer(a, a) - np.outer(b, b), np.outer(a, b) + np.outer(b, a)

U = 0.3
coefficients = {"kind": 0, "constraints": None, "linear": jnp.asarray([0.5 * U]),
                "quadratic": jnp.asarray([0.5 * U]), "beta": jnp.asarray([0.0]),
                "exchange": jnp.asarray([0.0]), "u_metric": jnp.asarray([0.5 * U])}

# H0: the minority channel is ns[0] (an atom whose majority is down), as Fe2 of FeO
phi_cf, delta = np.radians(40.0), 0.02
crystal = (0.06 * np.outer(u, u) + 0.5 * (np.outer(e1, e1) + np.outer(e2, e2))
           - delta * (np.cos(phi_cf) * GZ + np.sin(phi_cf) * GX)
           + 0.03 * (np.outer(u, a) + np.outer(a, u)))
bath = np.diag([-1.5, -1.2, 1.5, 1.8])
t0, t1 = 0.15 * rng.normal(size=(W, NB)), 0.15 * rng.normal(size=(W, NB))
KS = np.array([0.3, -0.3, 0.9, -0.9, 1.7, -1.7])
SHIFT = (0.0, -1.0)                      # channel 1 is the majority one
NOCC = (2 + 1, 2 + 5)


def h0(spin, k):
    h = np.zeros((W + NB, W + NB), dtype=complex)
    h[:W, :W] = crystal + SHIFT[spin] * np.eye(W)
    h[W:, W:] = bath
    h[:W, W:] = t0 + 1j * k * t1
    h[W:, :W] = h[:W, W:].conj().T
    return h


def constraint_energy(ns, gamma, target, lam):
    """The proposed collinear form: gamma (nfix, 2, W, W), one slot."""
    w = jnp.einsum("isab,sab->i", gamma, ns[:, 0])
    return 0.5 * lam * jnp.sum((w - target) ** 2)


def gamma_of(theta0):
    g = np.zeros((1, 2, W, W))
    g[0, 0] = -np.sin(theta0) * GZ + np.cos(theta0) * GX          # the minority channel is 0
    return jnp.asarray(g)


def potential_numpy(ns, gamma, lam):
    """Dudarev: v = U/2 - U n^T; the penalty: lambda w Gamma."""
    v = 0.5 * U * np.eye(W)[None, None] - U * np.swapaxes(ns, -1, -2)
    if gamma is not None:
        g = np.asarray(gamma)
        w = np.einsum("isab,sab->i", g, ns[:, 0])
        v[:, 0] += lam * np.einsum("i,isab->sab", w, g)
    return v


def energy_numpy(ns):
    return float(0.5 * U * (np.einsum("snaa->", ns) - np.einsum("snab,snba->", ns, ns)))


def step(ns_in, gamma, lam):
    """One iteration: potential from ns_in, diagonalise, ns_out and the scalars of run_scf."""
    v_ns = potential_numpy(ns_in, gamma, lam)
    ns_out = np.zeros_like(ns_in)
    eband = bare = 0.0
    hermitian = 0.0
    for spin in (0, 1):
        for k in KS:
            h = h0(spin, k)
            full = h.copy()
            full[:W, :W] += v_ns[spin, 0]                 # V = sum_ij |phi_i> v_ij <phi_j|
            hermitian = max(hermitian, np.abs(full - full.conj().T).max())
            e, c = np.linalg.eigh(full)
            occ = c[:, :NOCC[spin]]
            eband += e[:NOCC[spin]].sum() / len(KS)
            bare += np.real(np.einsum("an,ab,bn->", occ.conj(), h, occ)) / len(KS)
            p = occ[:W]                                   # p[a, n] = <phi_a|psi_n>
            ns_out[spin, 0] += np.einsum("an,cn->ac", p.conj(), p).real / len(KS)
    deband = -float(np.sum(ns_out * v_ns))
    eth = energy_numpy(ns_out)
    return ns_out, eband + deband + eth, bare + eth, hermitian


def scf(theta_seed, gamma=None, lam=0.0, beta=0.3, tol=1e-12, start=None, maxiter=4000):
    if start is None:
        v = np.cos(theta_seed / 2) * a + np.sin(theta_seed / 2) * b
        ns = np.zeros((2, 1, W, W)); ns[1, 0] = np.eye(W); ns[0, 0] = np.outer(v, v)
    else:
        ns = start.copy()
    for it in range(1, maxiter + 1):
        ns_out, total, direct, hermitian = step(ns, gamma, lam)
        err = np.abs(ns_out - ns).max()
        if err < tol:
            return ns_out, total, direct, it, hermitian
        if not np.isfinite(err) or err > 50:
            break
        ns = ns + beta * (ns_out - ns)
    return ns_out, total, direct, -it, hermitian


def tau_of(ns):
    return np.array([np.sum(GZ * ns[0, 0]), np.sum(GX * ns[0, 0])])        # (tau_z, tau_x)


def report(ns, theta0):
    tz, tx = tau_of(ns)
    par = np.cos(theta0) * tz + np.sin(theta0) * tx
    perp = -np.sin(theta0) * tz + np.cos(theta0) * tx
    return np.degrees(np.arctan2(tx, tz)), np.hypot(tz, tx), par, perp


print("\n=== 0. the numpy forms of the loop against the package and jax.grad ===")
probe = rng.normal(size=(2, 1, W, W)); probe = 0.5 * (probe + np.swapaxes(probe, -1, -2))
gprobe = gamma_of(0.4)
ref = np.asarray(hubbard_potential(jnp.asarray(probe), coefficients)
                 + jax.grad(constraint_energy)(jnp.asarray(probe), gprobe, jnp.zeros(1), 0.7))
print("  |v_numpy - (hubbard_potential + grad penalty)| =", np.abs(potential_numpy(probe, gprobe, 0.7) - ref).max(),
      "  |E_numpy - hubbard_energy| =", abs(energy_numpy(probe) - float(hubbard_energy(jnp.asarray(probe), coefficients))))

print("\n=== 1. the free run, and the assembled total against Tr(H0 P) + E_U ===")
ns_free, e_free, direct, it, herm = scf(np.radians(40.0))
th, length, _, _ = report(ns_free, 0.0)
print(f"  free run: {it} iterations, theta = {th:.4f} deg, |tau| = {length:.5f}, E = {e_free:.10f}, "
      f"|assembled - direct| = {abs(e_free - direct):.1e}, traces {np.trace(ns_free[0, 0]):.4f} {np.trace(ns_free[1, 0]):.4f}")

print("\n=== 2. constrained runs: the miss, the slope, and the finite difference ===")
lam = 1.0
rows = []
for deg in (60.0, 64.0, 68.0, 72.0, 76.0):
    theta0 = np.radians(deg)
    ns, e, direct, it, herm = scf(theta0, gamma_of(theta0), lam)
    th, length, par, perp = report(ns, theta0)
    eperp = np.array([-np.sin(theta0), np.cos(theta0)])
    g = -lam * perp * eperp                                 # dE/dtau in the (tau_z, tau_x) plane
    rows.append((deg, th, length, par, perp, e, g, tau_of(ns)))
    print(f"  target {deg:5.1f}: {it:4d} it, theta = {th:8.4f}, |tau| = {length:.5f}, tau_par = {par:+.5f}, "
          f"tau_perp = {perp:+.6f}, E - E_free = {e - e_free:+.3e}, penalty = {0.5 * lam * perp ** 2:.3e}, "
          f"slope -lam perp par = {-lam * perp * par:+.5e} Ry/rad, |assembled - direct| = {abs(e - direct):.1e}, "
          f"|H - H^dagger| = {herm:.1e}, radial slope -lam perp^2/|tau| = {-lam * perp ** 2 / length:+.3e}")
print("  neighbouring pairs: E2 - E1 against the trapezoid of -lambda tau_perp e_perp . dtau")
for r1, r2 in zip(rows[:-1], rows[1:]):
    de = r2[5] - r1[5]
    measured = 0.5 * (r1[6] + r2[6]) @ (r2[7] - r1[7])
    # the plan's short form, at fixed length: slope * d(theta measured)
    short = 0.5 * (-lam * r1[4] * r1[3] - lam * r2[4] * r2[3]) * np.radians(r2[1] - r1[1])
    # the wrong reference: the same slope against the step of the targets
    wrong = 0.5 * (-lam * r1[4] * r1[3] - lam * r2[4] * r2[3]) * np.radians(r2[0] - r1[0])
    print(f"   {r1[0]:.0f} -> {r2[0]:.0f}: dE = {de:+.6e}; gradient in the tau plane {measured:+.6e} "
          f"(ratio {measured / de:.4f}); slope times measured angle {short:+.6e} ({short / de:.4f}); "
          f"slope times target angle {wrong:+.6e} ({wrong / de:.4f}); with the sign reversed {-measured / de:+.4f}")

print("\n=== 3. the same target at several lambda: the miss, and E(lambda) as a second finite difference ===")
theta0 = np.radians(70.0)
eperp = np.array([-np.sin(theta0), np.cos(theta0)])
previous = None
for lam in (0.125, 0.25, 0.5, 1.0, 2.0, 4.0):
    ns, e, direct, it, herm = scf(theta0, gamma_of(theta0), lam, beta=0.1)
    th, length, par, perp = report(ns, theta0)
    g = -lam * perp * eperp
    line = (f"  lambda = {lam:5.3f}: {it:5d} it (beta 0.1), theta = {th:8.4f}, miss = {th - 70.0:+.4f} deg, "
            f"|tau| = {length:.5f}, tau_perp = {perp:+.6f}, lambda tau_perp = {lam * perp:+.6f}, E - E_free = {e - e_free:+.4e}")
    if previous is not None:
        de = e - previous[0]
        fd = 0.5 * (g + previous[1]) @ (tau_of(ns) - previous[2])
        line += f"; dE = {de:+.4e} against {fd:+.4e} (ratio {fd / de:.4f})"
    previous = (e, g, tau_of(ns))
    print(line)

print("\n=== 4. plain linear mixing against lambda (iterations; a minus sign is 'did not converge') ===")
for beta in (0.3, 0.1):
    out = []
    for lam in (0.0, 0.25, 1.0, 2.0, 4.0, 8.0, 16.0):
        gamma = gamma_of(theta0) if lam else None
        _, _, _, it, _ = scf(theta0, gamma, lam, beta=beta, maxiter=6000)
        out.append(f"lambda {lam:g}: {it}")
    print(f"  beta = {beta}: " + ", ".join(out))

print("\n=== 5. the response of tau_perp to its own field, which sets the limit of lambda ===")
# chi = d tau_perp(out) / d h at a frozen potential, h the coefficient of Gamma_perp in the minority channel
ns0, *_ = scf(theta0, gamma_of(theta0), 1.0, beta=0.1)
v0 = np.asarray(hubbard_potential(jnp.asarray(ns0), coefficients))
gperp = np.asarray(gamma_of(theta0))[0, 0]


def tau_perp_at(h):
    out = 0.0
    for k in KS:
        full = h0(0, k); full[:W, :W] += v0[0, 0] + h * gperp
        e, c = np.linalg.eigh(full)
        p = c[:W, :NOCC[0]]
        out += np.sum(gperp * np.einsum("an,cn->ac", p.conj(), p).real) / len(KS)
    return out


chi = (tau_perp_at(1e-4) - tau_perp_at(-1e-4)) / 2e-4
print(f"  chi = d tau_perp / d h = {chi:+.4f} per Ry (bare, at a frozen potential); U chi = {U * chi:+.3f}")
print(f"  linear mixing of this one mode converges for beta (1 + (lambda - U_eff) |chi|) < 2: "
      f"lambda < {(2 / 0.3 - 1) / abs(chi) + U:.2f} Ry at beta 0.3, {(2 / 0.1 - 1) / abs(chi) + U:.2f} Ry at beta 0.1")
