"""Second read, probe 2: the route's velocity of a spiral with projectors (si2) against a
central finite difference of the dense H built by fresh Calculations on explicit k-lists
shifted by +-delta (no at_kcart on the reference side), aligned by Miller index."""
import sys
import warnings
from pathlib import Path

import jax
import numpy as np

import defuqumat

print("defuqumat:", defuqumat.__file__)
ROOT = Path(defuqumat.__file__).resolve().parents[1] / "tests"
sys.path.insert(0, str(ROOT / "unit"))
import test_kpm_spiral as fast  # noqa: E402

from defuqumat.kpm.conductivity import apply_velocity, velocity_tangents  # noqa: E402
from defuqumat.system.spiral import spiral_kcart  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402

DELTA = 2.0e-4  # 1/bohr


def miller(h):
    n1, n2, n3 = h.grid
    index = np.asarray(h.fft_index)
    a, b, c = index // (n2 * n3), (index // n3) % n2, index % n3
    return np.stack([np.where(a > n1 // 2, a - n1, a), np.where(b > n2 // 2, b - n2, b),
                     np.where(c > n3 // 2, c - n3, c)], axis=-1)


def explicit(text, kcrys):
    head = text[: text.index("K_POINTS")]
    lines = "\n".join(f" {k[0]:.14f} {k[1]:.14f} {k[2]:.14f} 1.0" for k in kcrys)
    return head + f"K_POINTS {{crystal}}\n {len(kcrys)}\n{lines}\n"


def run(cell_name, label):
    base_text = fast._text(*fast.CELLS[cell_name])
    calc = fast._from_text(base_text)
    system = calc.system
    cell = system.cell
    nk = system.kpoints.nk
    density = calc.starting_density()
    (h,) = fixed_density_hamiltonians(calc, density)
    npwx = calc.basis.planewaves.npwx
    mask = np.asarray(calc.basis.planewaves.mask)
    mil = miller(h)
    k0 = np.asarray(system.kpoints.crystal(cell))
    kc0 = np.asarray(spiral_kcart(system.kpoints, system.spiral_q, cell))
    at = np.asarray(cell.at) * float(cell.alat) if np.max(np.abs(np.asarray(cell.at))) < 3 else np.asarray(cell.at)
    print(f"== {label}: nk {nk}, npwx {npwx}, nkb {getattr(h.projectors, 'nkb', '?')}, k crystal\n", k0)
    directions = {"z": np.array([0.0, 0.0, 1.0]), "x": np.array([1.0, 0.0, 0.0])}
    moving, tangents = velocity_tangents(calc, (h,), list(directions.values()))
    print("   moving kinetic is the stored one:",
          float(np.max(np.abs(np.asarray(moving[0][0]) - np.asarray(h.kinetic)))))
    eye = jax.numpy.eye(h.ndim, dtype=h.dtype)
    for d, (name, direction) in enumerate(directions.items()):
        # crystal shift of a cartesian delta along `direction`: k_crys = k_cart . a_i / (2 pi)
        shift = DELTA * (at @ direction) / (2.0 * np.pi)
        sides = []
        for sign in (+1.0, -1.0):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                other = fast._from_text(explicit(base_text, k0 + sign * shift))
            assert other.spiral and other.system.kpoints.nk == nk
            assert other.basis.dense.grid == calc.basis.dense.grid
            kc = np.asarray(spiral_kcart(other.system.kpoints, other.system.spiral_q, cell))
            err = np.max(np.abs(kc - (kc0 + sign * DELTA * direction)))
            assert err < 1e-12, err
            (ho,) = fixed_density_hamiltonians(other, density)
            sides.append((other, ho, miller(ho), np.asarray(other.basis.planewaves.mask)))
        worst = worst_kin = worst_cross = scale = 0.0
        for ik in range(nk):
            out = np.asarray(apply_velocity(h, moving[0], tangents[d][0], eye, ik))
            route = out.T  # V[:, i] = V e_i
            # common live plane waves, per component
            idx0, idxs = [], [[], []]
            for comp, row in ((0, ik), (1, nk + ik)):
                maps = []
                for other, ho, mo, masko in sides:
                    table = {tuple(m): j for j, m in enumerate(mo[row]) if masko[row, j]}
                    maps.append(table)
                for j in np.flatnonzero(mask[row]):
                    key = tuple(mil[row, j])
                    if key in maps[0] and key in maps[1]:
                        idx0.append(comp * npwx + j)
                        for s in (0, 1):
                            idxs[s].append(comp * sides[s][0].basis.planewaves.npwx + maps[s][key])
            idx0 = np.array(idx0)
            mats = []
            for s in (0, 1):
                m = np.asarray(sides[s][1].matrix(ik))
                ii = np.array(idxs[s])
                mats.append(m[np.ix_(ii, ii)])
            fd = (mats[0] - mats[1]) / (2.0 * DELTA)
            got = route[np.ix_(idx0, idx0)]
            # the kinetic velocity alone, by hand
            kpg = fast._kpg(calc)
            comp = idx0 // npwx
            pw = idx0 % npwx
            rows = np.where(comp == 0, ik, nk + ik)
            kin = np.diag(2.0 * (kpg[rows, pw] @ direction))
            worst = max(worst, float(np.max(np.abs(got - fd))))
            worst_kin = max(worst_kin, float(np.max(np.abs(got - kin))))
            scale = max(scale, float(np.max(np.abs(fd))))
            # arm: the nonlocal part of the down-down block taken from the up-up block at
            # the same Miller indices (what "k for both halves" would resemble)
            non = fd - kin
            upm = {tuple(mil[ik, p]): n for n, (c, p) in enumerate(zip(comp, pw)) if c == 0}
            pairs = [(n, upm[tuple(mil[nk + ik, p])]) for n, (c, p) in enumerate(zip(comp, pw))
                     if c == 1 and tuple(mil[nk + ik, p]) in upm]
            if pairs:
                dn = np.array([a for a, _ in pairs]); up = np.array([b for _, b in pairs])
                worst_cross = max(worst_cross, float(np.max(np.abs(
                    non[np.ix_(dn, dn)] - non[np.ix_(up, up)]))))
            if ik == 0:
                print(f"   {name}: ik 0 common plane waves {len(idx0)} of {int(mask[ik].sum() + mask[nk + ik].sum())}")
        print(f"   {name}: max |V_route - V_fd| = {worst:.3e}   (scale max|V_fd| = {scale:.3e})")
        print(f"   {name}: max |V_route - V_kinetic| = {worst_kin:.3e}  (the nonlocal velocity)")
        print(f"   {name}: arm, nonlocal dd block against uu block at the same Miller = {worst_cross:.3e}",
              flush=True)


run("si2", "si2 planar spiral, Si.pz-vbc, 6 Ry")
jax.clear_caches()
# the conical two-species cell with silicon: B'_y /= 0 and projectors
fast.CELLS["c2-si"] = ("h2-chain-spiral-cone.in", (
    (" H1  1.008  H.pz-vbc.UPF", " Si1 28.086 Si.pz-vbc.UPF"),
    (" H2  1.008  H.pz-vbc.UPF", " Si2 28.086 Si.pz-vbc.UPF"),
    (" H1 0.0000000000", " Si1 0.0000000000"), (" H2 3.0000000000", " Si2 3.0000000000"),
    ("nbnd = 8", "nbnd = 12")))
try:
    run("c2-si", "conical two-species cell with Si.pz-vbc, 6 Ry")
except Exception as error:  # noqa: BLE001
    import traceback
    traceback.print_exc()
