"""Verifier: a nonsymmorphic magnetic wedge (hcp, moment in the basal plane) against the whole grid.

usage: hcp.py <cell> <stage...>
  cell: hcpni-x  hcp Ni, Ni.rel-pbe-nc-dojo at 40 Ry, moment along x (= a1), 3x3x2 unshifted
        hcpni-z  the same, moment along c
        hcpco-x  hcp Co, Co.rel-pbe-nd-rrkjus (ultrasoft), 25 Ry, moment along x, 3x3x2
  stage: scf (always first; read back from an npz if present), cond, sts
"""
import pickle
import sys
import time
import types
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
import jax.numpy as jnp

from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo.upf import read_upf
from defuqumat.scf.driver import run_scf
from defuqumat.system.builder import build_system
from defuqumat.system.kpoints import KPoints
from defuqumat.system.wedge import WedgeGroup

ROOT = Path(defuqumat.__file__).resolve().parents[1]
PSEUDO = ROOT / "tests" / "data" / "pseudo"
HERE = Path(__file__).resolve().parent
cell = sys.argv[1]
stages = sys.argv[2:]

# a "-333" suffix asks for the unshifted 3x3x3 grid, whose kz = 1/3 points are not fixed by
# the anti-unitary operations (on 3x3x2 every point is, so dropping them is a null control)
GRID = (3, 3, 3) if cell.endswith("-333") else (3, 3, 2)
base = cell.removesuffix("-333")
if base.startswith("hcpni"):
    angles = {"x": "angle1(1) = 90.0, angle2(1) = 0.0",
              "z": "angle1(1) = 0.0, angle2(1) = 0.0"}[base[-1]]
    text = f"""&control
   calculation = 'scf'
/
&system
   ibrav = 4, celldm(1) = 4.71, celldm(3) = 1.63, nat = 2, ntyp = 1,
   noncolin = .true., lspinorb = .true., ecutwfc = 40.0, nbnd = 56,
   occupations = 'smearing', smearing = 'mv', degauss = 0.02,
   starting_magnetization(1) = 0.3, {angles}
/
&electrons
   conv_thr = 1.0e-10, mixing_beta = 0.3
/
ATOMIC_SPECIES
Ni 58.69 Ni.rel-pbe-nc-dojo.UPF
ATOMIC_POSITIONS crystal
Ni 0.000000 0.000000 0.000000
Ni 0.333333333333 0.666666666667 0.500000
K_POINTS automatic
3 3 2 0 0 0
"""
elif base == "hcpco-x":
    text = """&control
   calculation = 'scf'
/
&system
   ibrav = 4, celldm(1) = 4.74, celldm(3) = 1.62, nat = 2, ntyp = 1,
   noncolin = .true., lspinorb = .true., ecutwfc = 25.0, ecutrho = 200.0, nbnd = 34,
   occupations = 'smearing', smearing = 'mv', degauss = 0.02,
   starting_magnetization(1) = 0.5, angle1(1) = 90.0, angle2(1) = 0.0
/
&electrons
   conv_thr = 1.0e-10, mixing_beta = 0.3
/
ATOMIC_SPECIES
Co 58.933 Co.rel-pbe-nd-rrkjus.UPF
ATOMIC_POSITIONS crystal
Co 0.000000 0.000000 0.000000
Co 0.333333333333 0.666666666667 0.500000
K_POINTS automatic
3 3 2 0 0 0
"""
else:
    raise SystemExit(cell)
text = text.replace("3 3 2 0 0 0", f"{GRID[0]} {GRID[1]} {GRID[2]} 0 0 0")

system = build_system(parse_pw_input(text))
pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
sym = system.symmetry_group()
t_rev = np.asarray(sym.t_rev_array())
translations = np.asarray(sym.translations).reshape(-1, 3)
print(f"{cell}: nsym {len(t_rev)}, t_rev {int(t_rev.sum())}, wedge nk {system.kpoints.nk}, "
      f"nspin_mag {system.nspin_mag}", flush=True)
for r, t, a in zip(sym.rotation_array(), translations, t_rev):
    print(f"   op t_rev={a} det={int(round(np.linalg.det(np.asarray(r, float))))} "
          f"translation {np.round(t, 4)}", flush=True)

store = HERE / f"{cell}-scf.npz"
if store.exists():
    saved = np.load(store, allow_pickle=True)
    scf = pickle.loads(saved["scf"].item())
    print("SCF read from", store.name, flush=True)
else:
    t0 = time.time()
    full = run_scf(system, pseudos, conv_thr=1.0e-10, max_iterations=200)
    print(f"SCF {time.time() - t0:.0f} s, converged {full.converged}, iterations "
          f"{full.iterations}, E {full.total_energy:.10f}, m {full.magnetization_vector}, "
          f"eF {full.fermi_energy}", flush=True)
    scf = types.SimpleNamespace(density=np.asarray(full.density),
                                fermi_energy=float(full.fermi_energy),
                                eigenvalues=np.asarray(full.eigenvalues),
                                magnetic_field=getattr(full, "magnetic_field", None),
                                field_scale=getattr(full, "field_scale", None),
                                magnetization_vector=np.asarray(full.magnetization_vector))
    np.savez(store, scf=np.array(pickle.dumps(scf), dtype=object))
e = np.asarray(scf.eigenvalues).reshape(-1, np.asarray(scf.eigenvalues).shape[-1])
gaps = {n: float(np.min(e[:, n] - e[:, n - 1])) for n in range(20, e.shape[1])}
best = sorted(gaps.items(), key=lambda kv: -kv[1])[:6]
print("cut gaps (nbnd: min_k e_n - e_{n-1}, Ry), best:", [(n, f"{g:.2e}") for n, g in best],
      flush=True)


def full_mesh(n):
    axes = [np.arange(m) / m for m in n]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return KPoints.from_crystal(points, np.full(len(points), 1.0 / len(points)),
                                system.cell, precision=system.kpoints.precision)


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def hall(t):
    t = np.asarray(t)
    return 0.5 * (t - np.swapaxes(t, -1, -2))


def sym_part(t):
    t = np.asarray(t)
    return 0.5 * (t + np.swapaxes(t, -1, -2))


def as_unitary(g):
    return WedgeGroup(g.rotations, np.zeros_like(g.antiunitary), g.crystal, g.translations)


def dropped(g):
    keep = ~np.asarray(g.antiunitary)
    return WedgeGroup(g.rotations[keep], g.antiunitary[keep], g.crystal[keep],
                      g.translations[keep])


captured = []
original = WedgeGroup.average


def recording(self, tensor, axes, antiunitary_image=None):
    captured.append((self, np.array(tensor), axes, antiunitary_image))
    return original(self, tensor, axes, antiunitary_image)


WedgeGroup.average = recording
density = jnp.asarray(scf.density)

if "cond" in stages:
    from defuqumat.workflows.conductivity import run_conductivity
    nbnd = int(sys.argv[sys.argv.index("cond") + 1]) if (
        len(sys.argv) > sys.argv.index("cond") + 1
        and sys.argv[sys.argv.index("cond") + 1].isdigit()) else best[0][0]
    opts = dict(nbnd=nbnd, window=0.6, nw=61, broadening=0.02,
                fermi_energy=scf.fermi_energy)
    captured.clear()
    t0 = time.time()
    w = run_conductivity(system, pseudos, density, **opts)
    raw = list(captured)
    t1 = time.time()
    h = run_conductivity(system, pseudos, density, kpoints=full_mesh(GRID), **opts)
    print(f"== conductivity nbnd {nbnd}: wedge {t1 - t0:.0f} s, whole {time.time() - t1:.0f} s; "
          f"cut gap {w.band_cut_gap:.3e}/{h.band_cut_gap:.3e}; dropped pairs "
          f"{w.degenerate_pairs}/{h.degenerate_pairs}", flush=True)
    W, H = np.asarray(w.sigma), np.asarray(h.sigma)
    print(f"  sigma all components {rel(W, H):.3e}; interband {rel(w.interband, h.interband):.3e}")
    print(f"  symmetric {rel(sym_part(W), sym_part(H)):.3e}; Hall (own scale) "
          f"{rel(hall(W), hall(H)):.3e}; max|Hall|/max|sigma| {np.max(np.abs(hall(H))) / np.max(np.abs(H)):.3e}")
    freq = np.asarray(h.frequencies)
    hi = freq > 0.1
    for name, f in (("Re", np.real), ("Im", np.imag)):
        print(f"  {name} part at w > 0.1 Ry: symmetric {rel(f(sym_part(W[hi])), f(sym_part(H[hi]))):.3e}, "
              f"Hall {rel(f(hall(W[hi])), f(hall(H[hi]))):.3e} (own scale "
              f"{np.max(np.abs(f(hall(H[hi])))):.3e})")
    np.set_printoptions(precision=6, suppress=False, linewidth=140)
    print("  whole sigma at w index 30 (Ry", freq[30], "):\n", H[30])
    print("  wedge sigma at w index 30:\n", W[30])
    print("  hall_conductivity S/cm wedge:\n", np.round(w.hall_conductivity, 4),
          "\n  whole:\n", np.round(h.hall_conductivity, 4))
    print(f"  plasma diagonal wedge {np.diag(w.plasma)} whole {np.diag(h.plasma)}")
    g, inter_raw, axes, image = raw[0]
    print(f"  group {g.order}, anti-unitary {int(np.sum(g.antiunitary))}, "
          f"with a fractional translation {int(np.sum(np.any(np.abs(g.translations) > 1e-6, axis=1)))}")
    for name, value in (("uncompleted", inter_raw),
                        ("anti-unitary as unitary", as_unitary(g).average(inter_raw, axes)),
                        ("anti-unitary dropped", dropped(g).average(inter_raw, axes))):
        print(f"  control {name:24s}: all {rel(value, h.interband):.3e}, symmetric "
              f"{rel(sym_part(value), sym_part(h.interband)):.3e}, Hall "
              f"{rel(hall(value), hall(h.interband)):.3e}", flush=True)

if "sts" in stages:
    import defuqumat.workflows.stm as stm
    from defuqumat.workflows.stm import run_sts
    sampled = []
    sample = stm.sample_spectrum

    def recording_sample(*args, **kwargs):
        out = sample(*args, **kwargs)
        sampled.append(np.array(out[0]))
        return out

    stm.sample_spectrum = recording_sample
    result = types.SimpleNamespace(**vars(scf))
    result.density = density
    energies = scf.fermi_energy + np.linspace(-0.04, 0.04, 3)
    nbnd = 44 if cell.startswith("hcpni") else 26
    # 0.3, a generic plane: 0.25 lies half way between the two layers, a special one
    geometry = dict(height=0.3, axis=2, shape=(6, 6))
    t0 = time.time()
    whole = run_sts(system, pseudos, result, energies=energies, grid=GRID, nbnd=nbnd,
                    conv_thr=1.0e-12, **geometry)
    t1 = time.time()
    sampled.clear()
    wedge = run_sts(system, pseudos, result, energies=energies, kpoints=system.kpoints,
                    nbnd=nbnd, conv_thr=1.0e-12, **geometry)
    raw = sampled[0]
    print(f"== STS: whole {t1 - t0:.0f} s, wedge {time.time() - t1:.0f} s; raw {raw.shape}",
          flush=True)
    nch = int(system.nspin_mag)
    W = np.asarray(wedge.values_by_spin).reshape(nch, len(energies), -1)
    H = np.asarray(whole.values_by_spin).reshape(nch, len(energies), -1)
    names = ("n", "m_x", "m_y", "m_z")
    for c in range(nch):
        print(f"  channel {names[c]}: wedge vs whole {rel(W[c], H[c]):.3e} of its own max "
              f"{np.max(np.abs(H[c])):.4e}")
    group = stm._refuse_a_reduced_k_set(system)
    keep = stm._spatial_operations(group)
    nop = len(keep)
    channels = raw.reshape(raw.shape[:2] + (nop, -1))
    anti = np.asarray(group.antiunitary)[keep]
    shifts = np.asarray(group.translations)[keep]
    print(f"  group {group.order}, spatial operations {nop}, anti-unitary {int(anti.sum())}, "
          f"with a translation {int(np.sum(np.any(np.abs(shifts) > 1e-6, axis=1)))}")
    print(f"  control charge, unitary half only: {rel(channels[0, :, ~anti].mean(axis=0), H[0]):.3e}")
    if nch == 4:
        rotations = np.asarray(group.rotations)[keep]
        det = np.sign(np.linalg.det(rotations))
        tr = np.where(anti, -1.0, 1.0)
        for label, signs, sub in (("not turned back", None, None),
                                  ("turned by R", det * tr, "s,sij,jesp->iesp"),
                                  ("no time-reversal sign", det, "s,sji,jesp->iesp"),
                                  ("no det(R)", tr, "s,sji,jesp->iesp")):
            c2 = channels.copy()
            if signs is not None:
                c2[1:] = np.einsum(sub, signs, rotations, channels[1:])
            c2 = c2.mean(axis=2)
            print(f"  control {label:22s}: " + ", ".join(
                f"{names[c]} {rel(c2[c], H[c]):.3e}" for c in range(1, 4)))
