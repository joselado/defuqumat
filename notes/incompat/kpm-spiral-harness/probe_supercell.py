"""KPM spiral plan, probe 2: the supercell identities, the LDOS and the conductivity.

Usage: probe_supercell.py <worktree> [cell] [n_moments]     cell in {h2, si2}

No SCF. The spiral at its starting density, and its four-cell supercell
diagonalised at that density unfolded onto it (``unfold_spiral_density``), so
the two Hamiltonians are the same operator written in two bases: the
supercell's one k-point holds the four spiral k-points as blocks (``k + q/2``
and ``k - q/2`` are odd eighths of ``b3``, the supercell's ``K + G`` too). The
supercell is an ordinary noncollinear run, the path P167 to P169 hold against
the dense matrices and the band sums. Both sides use one interval ``(centre,
half)``, taken from the supercell's Lanczos and widened.

  S1  exact DOS moments: ``4 sum_k w_k Tr T_n(H'_k)`` against ``Tr T_n(H'_K)``;
  S2  exact two-index conductivity moments ``mu^{ab}_{nm}`` the same way, with
      the spiral's velocity taken on its doubled list (``_kcart`` set to
      ``spiral_kcart``, which ``velocity_tangents`` reads before
      ``kpoints.cartesian``). Arms: both halves at ``k`` (``concat(k, k)``), and
      the halves exchanged (``k - q/2`` first);
  L   the LDOS moments of the spiral at a point, with the point vector built
      on each component's own rows (``fft_index[:nk]``, ``[nk:]``), against
      ``sum_n (|psi_up(r0)|^2 + |psi_dn(r0)|^2) T_n(e_n')`` from the dense
      eigenvectors and ``kplusg`` (no ``fft_index``). Arm: both halves on the
      up rows.
"""
import sys
import time
from pathlib import Path

import numpy as np

root = Path(sys.argv[1]).resolve()
cell = sys.argv[2] if len(sys.argv) > 2 else "h2"
N = int(sys.argv[3]) if len(sys.argv) > 3 else 16
sys.path.insert(0, str(root))
import defuqumat  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import defuqumat.kpm.dos as kdos  # noqa: E402
from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.kpm.bounds import spectral_interval  # noqa: E402
from defuqumat.kpm.conductivity import conductivity_moments, velocity_tangents  # noqa: E402
from defuqumat.kpm.moments import chebyshev_moments, live_mask  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf.driver import Calculation  # noqa: E402
from defuqumat.system.builder import build_system  # noqa: E402
from defuqumat.system.spiral import spiral_kcart  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402
from defuqumat.workflows.spiral import unfold_spiral_density  # noqa: E402

T0 = time.time()
PSEUDO = root / "tests" / "data" / "pseudo"
QE = root / "tests" / "data" / "qe"
H_TO_SI = ((" H 0.0000000000", " Si 0.0000000000"), (" H 3.0000000000", " Si 3.0000000000"),
           ("H  1.008  H.pz-vbc.UPF", "Si 28.086 Si.pz-vbc.UPF"))
CELLS = {
    "h2": (("ecutwfc = 25.0, ecutrho = 100.0", "ecutwfc = 6.0, ecutrho = 24.0"),),  # grids quadruple at 24 Ry
    "si2": (("ecutwfc = 25.0, ecutrho = 100.0", "ecutwfc = 6.0, ecutrho = 24.0"),) + H_TO_SI,
}


def stamp():
    return f"[t={time.time() - T0:.0f}s]"


def text_of(name, swaps):
    text = (QE / name).read_text()
    for old, new in swaps:
        if old.startswith(" H ") and name.startswith("h2-chain-4cell"):
            text = text.replace(old.replace("0000000000", ""), new.replace("0000000000", ""))
            continue
        assert old in text, (name, old)
        text = text.replace(old, new)
    return text


def calculation_of(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos)


swaps = CELLS[cell]
spiral = calculation_of(text_of("h2-chain-spiral.in", swaps))
super_text = (QE / "h2-chain-4cell.in").read_text()
for old, new in swaps:
    if old.startswith(" H "):
        super_text = super_text.replace(" H 0.", " Si 0.").replace(" H 3.", " Si 3.")
    else:
        assert old in super_text, old
        super_text = super_text.replace(old, new)
supercell = calculation_of(super_text)
grid = spiral.basis.dense.grid
assert supercell.basis.dense.grid == (grid[0], grid[1], 4 * grid[2]), (
    supercell.basis.dense.grid, grid)
density = spiral.starting_density()
lab = unfold_spiral_density(np.asarray(density), spiral.system.spiral_q, (1, 1, 4),
                            supercell.basis.dense.grid)
(hs,) = fixed_density_hamiltonians(spiral, density)
(hc,) = fixed_density_hamiltonians(supercell, jnp.asarray(lab))
ws = np.asarray(spiral.system.kpoints.weights)
wc = np.asarray(supercell.system.kpoints.weights)
print(stamp(), cell, "spiral nk", spiral.system.kpoints.nk, "live", np.asarray(live_mask(hs)).sum(1),
      "supercell nk", supercell.system.kpoints.nk, "live", np.asarray(live_mask(hc)).sum(1),
      "weights", ws.tolist(), wc.tolist(), "nkb", hs.projectors.nkb, hc.projectors.nkb,
      flush=True)
assert np.asarray(live_mask(hs)).sum() == np.asarray(live_mask(hc)).sum()

c1, h1, _ = spectral_interval((hc,), k_batch=None)
c2, h2_, _ = spectral_interval((hs,), k_batch=None)
low, high = min(c1 - h1, c2 - h2_), max(c1 + h1, c2 + h2_)
centre, half = 0.5 * (low + high), 0.5 * (high - low) * 1.02
print(stamp(), f"interval [{centre - half:.4f}, {centre + half:.4f}]", flush=True)

# --- S1: exact DOS moments ----------------------------------------------------
ms = kdos.kpm_moments((hs,), ws, centre, half, 2 * N, trace="exact", k_batch=None)[0, 0]
mc = kdos.kpm_moments((hc,), wc, centre, half, 2 * N, trace="exact", k_batch=None)[0, 0]
scale = 1.0 / ws.sum() * len(ws)  # sum_k Tr over the spiral's k against Tr at K
print(stamp(), f"S1 DOS exact: {scale} sum_k w Tr vs Tr_K: {np.max(np.abs(scale * ms - mc)):.2e}"
      f" of mu_0 {mc[0]:.1f}", flush=True)

# --- S2: conductivity, exact two-index moments -------------------------------
directions = [np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])]
key = jax.random.PRNGKey(0)


def moments_of(calc, h, weights):
    moving, tangents = velocity_tangents(calc, (h,), directions)
    tangent = tuple(t[0] for t in tangents)
    mu, norms, dos = conductivity_moments(h, moving[0], tangent, centre, half, key,
                                          jnp.asarray(weights), N, 1, kind="exact",
                                          k_batch=None)
    return np.asarray(mu), np.asarray(norms)


t = time.time()
mu_c, norms_c = moments_of(supercell, hc, wc)
print(stamp(), f"S2 supercell exact conductivity moments ({time.time() - t:.0f}s),"
      f" max |mu| {np.max(np.abs(mu_c)):.3e}, norms <= {norms_c.max():.6f}", flush=True)
kpts, q = spiral.system.kpoints, spiral.system.spiral_q
right = spiral_kcart(kpts, q, spiral.system.cell)
nk = kpts.nk
plain = jnp.asarray(kpts.cartesian(spiral.system.cell))
for label, kc in [("doubled list k+q/2, k-q/2", right),
                  ("arm: both halves at k", jnp.concatenate([plain, plain])),
                  ("arm: halves exchanged", jnp.concatenate([right[nk:], right[:nk]]))]:
    spiral.__dict__["_kcart"] = kc
    jax.clear_caches()
    try:
        mu_s, _ = moments_of(spiral, hs, ws)
        diff = np.abs(scale * mu_s - mu_c)
        print(stamp(), f"S2 spiral, {label}: zz {np.max(diff[0, 0]):.2e}, xx"
              f" {np.max(diff[1, 1]):.2e}, xz {np.max(diff[1, 0]):.2e}"
              f" of max |mu_zz| {np.max(np.abs(mu_c[0, 0])):.3e},"
              f" |mu_xx| {np.max(np.abs(mu_c[1, 1])):.3e}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(stamp(), f"S2 spiral, {label}: raised", type(exc).__name__, str(exc)[:200],
              flush=True)
spiral.__dict__.pop("_kcart", None)

# --- L: the LDOS at a point ---------------------------------------------------
point = np.array([0.1, 0.2, 0.3])
at = np.asarray(spiral.system.cell.at)
r0 = point @ at
volume = float(spiral.system.cell.volume)
kpg = np.asarray(spiral.basis.planewaves.kplusg(spiral.basis.smooth, spiral.basis_kpoints,
                                                spiral.system.cell))  # (2 nk, npwx, 3)
pmask = np.asarray(spiral.basis.planewaves.mask)
npwx = hs.npwx
mask = np.asarray(live_mask(hs))
n = np.arange(2 * N)
reference = np.zeros(2 * N)
for ik in range(nk):
    m = np.asarray(hs.matrix(ik))
    live = mask[ik]
    e, v = np.linalg.eigh(m[np.ix_(live, live)])
    full = np.zeros((hs.ndim, v.shape[1]), complex)
    full[live] = v
    value = np.zeros(v.shape[1])
    for half_index, row in ((0, ik), (1, nk + ik)):
        phase = np.where(pmask[row], np.exp(1j * kpg[row] @ r0), 0.0) / np.sqrt(volume)
        block = full[half_index * npwx:(half_index + 1) * npwx]
        value += np.abs(phase @ block) ** 2
    x = np.clip((e - centre) / half, -1, 1)
    reference += ws[ik] * value @ np.cos(n[None, :] * np.arccos(x)[:, None])


def point_vectors_by_rows(h, rows_up, rows_dn, kc_up, kc_dn):
    n1, n2, n3 = h.grid
    index = np.asarray(h.fft_index)
    a, b, c = index // (n2 * n3), (index // n3) % n2, index % n3
    miller = np.stack([np.where(a > n1 // 2, a - n1, a), np.where(b > n2 // 2, b - n2, b),
                       np.where(c > n3 // 2, c - n3, c)], axis=-1)
    hm = np.asarray(h.mask)

    def one(rows, kc):
        phase = 2.0 * np.pi * np.einsum("kgi,i->kg", miller[rows] + kc[:, None, :], point)
        return np.where(hm[rows], np.exp(-1j * phase), 0.0) / np.sqrt(volume)

    up, dn = one(rows_up, kc_up), one(rows_dn, kc_dn)
    zero = np.zeros_like(up)
    return jnp.asarray(np.stack([np.concatenate([up, zero], -1),
                                 np.concatenate([zero, dn], -1)], axis=1), dtype=hs.dtype)


kcrys = np.asarray(kpts.crystal(spiral.system.cell))
qv = np.asarray(q, dtype=float)
rows = np.arange(nk)
for label, vectors in [
    ("rows ik and nk + ik, k +- q/2", point_vectors_by_rows(hs, rows, nk + rows,
                                                             kcrys + qv / 2, kcrys - qv / 2)),
    ("rows ik and nk + ik, k on both (phase only)", point_vectors_by_rows(hs, rows, nk + rows,
                                                                          kcrys, kcrys)),
    ("arm: both halves on the up rows", point_vectors_by_rows(hs, rows, rows, kcrys, kcrys)),
]:
    raw = np.asarray(chebyshev_moments(hs, centre, half, key, N - 1, 2, kind="given",
                                       k_batch=None, given=vectors))
    got = np.einsum("k,krn->n", ws, raw)
    print(stamp(), f"L LDOS moments, {label}: {np.max(np.abs(got - reference)):.2e}"
          f" of mu_0 {reference[0]:.4e}", flush=True)
print(stamp(), "DONE", flush=True)
