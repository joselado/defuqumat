"""A magnetic insulator: AlAs with spin-orbit coupling in B along z, symmetry on.

usage: alas.py <what...>   what in: cond metric shg
"""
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
CASES = ROOT / "tests" / "data" / "qe"
PSEUDO = ROOT / "tests" / "data" / "pseudo"
HERE = Path(__file__).resolve().parent
cell = sys.argv[1]
what = sys.argv[2:] or ["cond", "metric", "shg"]

if cell == "alas-b":
    N, NBND = 4, 16
    text = (CASES / "alas-magnetoelectric.in").read_text().replace(
        "nosym = .true., noinv = .true.,", "").replace(" 2 2 2 0 0 0", f" {N} {N} {N} 0 0 0")
elif cell.startswith("se-b"):
    N, NBND = 3, 30
    field = 0.02
    text = (CASES / "se-trigonal-soc.in").read_text().replace(
        "nosym = .true., noinv = .true.,",
        f"starting_magnetization(1) = 0.01, angle1(1) = 0.0, B_field(3) = {field},").replace(
        " 2 2 2 0 0 0", f" {N} {N} {N} 0 0 0")
elif cell == "h3-col":
    N, NBND = (1, 1, 8), 19
    text = (CASES / "h3-chain-lsda-fixed.in").read_text().replace(
        "nosym = .true.", "").replace("noinv = .true.", "")
else:
    raise SystemExit(cell)
system = build_system(parse_pw_input(text))
pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
t_rev = np.asarray(system.symmetry_group().t_rev_array())
print(f"{cell}: nsym {len(t_rev)}, t_rev {int(t_rev.sum())}, wedge nk {system.kpoints.nk}",
      flush=True)

store = HERE / f"{cell}-{np.prod(N)}-scf.npz"
import pickle
pstore = store.with_suffix(".field.pkl")
if store.exists() and pstore.exists():
    saved = np.load(store, allow_pickle=True)
    field, field_scale = pickle.loads(pstore.read_bytes())
    scf = types.SimpleNamespace(density=jnp.asarray(saved["density"]),
                                magnetic_field=field, field_scale=field_scale)
    print("SCF read from", store.name, flush=True)
else:
    t0 = time.time()
    scf = run_scf(system, pseudos, conv_thr=1.0e-10, max_iterations=200)
    print(f"SCF {time.time() - t0:.0f} s, converged {scf.converged}, iterations "
          f"{scf.iterations}, E {scf.total_energy:.10f}, m {scf.magnetization_vector}, "
          f"homo {scf.homo}, lumo {scf.lumo}, cut gap {scf.cut_gap}", flush=True)
    np.savez(store, density=np.asarray(scf.density))
    pstore.write_bytes(pickle.dumps((scf.magnetic_field, scf.field_scale)))
FIELD = dict(field=scf.magnetic_field, field_scale=scf.field_scale)


FIELD = dict(field=scf.magnetic_field, field_scale=scf.field_scale)


def full_mesh(n):
    n = (n,) * 3 if np.isscalar(n) else tuple(n)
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
whole_k = full_mesh(N)

if "cond" in what:
    from defuqumat.workflows.conductivity import run_conductivity
    opts = dict(nbnd=NBND, window=0.8, nw=61, broadening=0.02)
    captured.clear()
    t0 = time.time()
    w = run_conductivity(system, pseudos, scf.density, **FIELD, **opts)
    raw = list(captured)
    h = run_conductivity(system, pseudos, scf.density, **FIELD, kpoints=whole_k, **opts)
    print(f"== conductivity ({time.time() - t0:.0f} s), cut gap wedge {w.band_cut_gap:.3e} "
          f"whole {h.band_cut_gap:.3e}")
    print(f"  sigma all {rel(w.sigma, h.sigma):.3e}, symmetric {rel(sym_part(w.sigma), sym_part(h.sigma)):.3e}, "
          f"Hall (own scale) {rel(hall(w.sigma), hall(h.sigma)):.3e}")
    print(f"  max|Hall| / max|sigma| whole {np.max(np.abs(hall(h.sigma))) / np.max(np.abs(h.sigma)):.3e}")
    print(f"  hall_conductivity S/cm wedge {np.round(w.hall_conductivity[0, 1], 6)} whole "
          f"{np.round(h.hall_conductivity[0, 1], 6)}; whole |s_xz|,|s_yz| "
          f"{np.max(np.abs(np.asarray(h.sigma)[:, 0, 2])):.2e} {np.max(np.abs(np.asarray(h.sigma)[:, 1, 2])):.2e}")
    g, inter_raw, axes, image = raw[0]
    print(f"  group {g.order}, anti-unitary {int(np.sum(g.antiunitary))}")
    for name, value in (("uncompleted", inter_raw),
                        ("as unitary", as_unitary(g).average(inter_raw, axes)),
                        ("dropped", dropped(g).average(inter_raw, axes))):
        print(f"  control {name:12s}: all {rel(value, h.interband):.3e}, symmetric "
              f"{rel(sym_part(value), sym_part(h.interband)):.3e}, Hall {rel(hall(value), hall(h.interband)):.3e}")

if "metric" in what:
    from defuqumat.workflows.geometry import run_quantum_metric
    captured.clear()
    t0 = time.time()
    w = run_quantum_metric(system, pseudos, scf.density, **FIELD, nbnd=NBND)
    raw = list(captured)
    h = run_quantum_metric(system, pseudos, scf.density, **FIELD, nbnd=NBND, kpoints=whole_k)
    lw, lh = np.asarray(w.localization_tensor), np.asarray(h.localization_tensor)
    print(f"== quantum metric ({time.time() - t0:.0f} s): localization wedge vs whole {rel(lw, lh):.3e}")
    print(f"  whole:\n{np.round(lh, 8)}\n  wedge:\n{np.round(lw, 8)}")
    aniso = lambda t: t[0, 0] - t[2, 2]
    print(f"  xx - zz: wedge {aniso(lw):.6e} whole {aniso(lh):.6e}")
    g, loc_raw, axes, image = raw[0]
    print(f"  control uncompleted: {rel(loc_raw, lh):.3e}; dropped {rel(dropped(g).average(loc_raw, axes), lh):.3e}")

if "shg" in what:
    from defuqumat.workflows.shg import run_shg
    opts = dict(nbnd=NBND, window=0.6, nw=61, broadening=0.02)
    captured.clear()
    t0 = time.time()
    w = run_shg(system, pseudos, scf.density, **FIELD, **opts)
    raw = list(captured)
    h = run_shg(system, pseudos, scf.density, **FIELD, kpoints=whole_k, **opts)
    cw, ch = np.asarray(w.chi), np.asarray(h.chi)
    print(f"== SHG ({time.time() - t0:.0f} s): chi wedge vs whole {rel(cw, ch):.3e}, "
          f"cut gap {w.band_cut_gap:.3e}/{h.band_cut_gap:.3e}")
    # components the nonmagnetic Td forbids: anything but xyz-type (a, b, c all different)
    allowed = np.zeros((3, 3, 3), bool)
    for a, b, c in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        allowed[a, b, c] = True
    print(f"  whole max|chi| {np.max(np.abs(ch)):.4e}, max over Td-forbidden {np.max(np.abs(ch[:, ~allowed])):.4e}; "
          f"wedge vs whole on Td-forbidden (own scale) {rel(cw[:, ~allowed], ch[:, ~allowed]):.3e}")
    print(f"  captured {len(raw)} averages")
    # the first two captured are the full-band A and B
    if len(raw) >= 2:
        g, a_raw, axes, _ = raw[0]
        _, b_raw, _, _ = raw[1]
        from defuqumat.response.shg import CHI2_AU_TO_PM_PER_V
        old = original(g, a_raw, axes).sum(axis=0) * CHI2_AU_TO_PM_PER_V
        print(f"  control 'real part per k, every operation a rotation': {rel(old, ch):.3e}, "
              f"Td-forbidden {rel(old[:, ~allowed], ch[:, ~allowed]):.3e}")
        uncompleted = (a_raw + 1j * b_raw).sum(axis=0) * CHI2_AU_TO_PM_PER_V
        print(f"  control uncompleted: {rel(uncompleted, ch):.3e}")

if "shift" in what:
    from defuqumat.workflows.photocurrent import run_shift_current
    import defuqumat.response.photocurrent as pc
    if "shift-optin" in what:
        # the measurement itself: let the shift current past the magnetic guard
        from defuqumat.system.wedge import wedge_group as _wg
        pc.wedge_group = lambda *a, **k: _wg(*a, **{**k, "magnetic": True})
    opts = dict(nbnd=NBND, window=0.9, nw=61, broadening=0.02)
    captured.clear()
    t0 = time.time()
    w = run_shift_current(system, pseudos, scf.density, **FIELD, **opts)
    raw = list(captured)
    h = run_shift_current(system, pseudos, scf.density, **FIELD, kpoints=whole_k, **opts)
    sw, sh = np.asarray(w.sigma), np.asarray(h.sigma)
    print(f"== shift current ({time.time() - t0:.0f} s): wedge vs whole {rel(sw, sh):.3e}, "
          f"cut gap {w.band_cut_gap:.3e}/{h.band_cut_gap:.3e}, max {np.max(np.abs(sh)):.4e}")
    if raw:
        g, s_raw, axes, _ = raw[0]
        print(f"  group {g.order}, anti-unitary {int(np.sum(g.antiunitary))}")
        print(f"  control uncompleted {rel(s_raw, sh):.3e}; dropped "
              f"{rel(dropped(g).average(s_raw, axes), sh):.3e}; conjugated as SHG would "
              f"{rel(g.average(s_raw, axes, lambda t: -t), sh):.3e}")
