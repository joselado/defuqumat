"""Verifier: a magnetic insulator whose group has a threefold axis and anti-unitary mirrors.

usage: ins111.py <cell> <what...>
  cell: alas-111  zincblende AlAs (alas-magnetoelectric.in without nosym/noinv), the field
                  and the starting moment along [111], |B| = 0.05 Ry, unshifted 4x4x4. Td with
                  an axial vector along [111] leaves 3m': C3 unitary, the three mirrors that
                  hold [111] anti-unitary.
  what: scf (always), cond, shg, metric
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
CASES = ROOT / "tests" / "data" / "qe"
PSEUDO = ROOT / "tests" / "data" / "pseudo"
HERE = Path(__file__).resolve().parent
cell = sys.argv[1]
what = sys.argv[2:]

if cell == "alas-111":
    N, NBND = 4, 16
    b = 0.05 / np.sqrt(3.0)
    text = (CASES / "alas-magnetoelectric.in").read_text()
    for old, new in (("nosym = .true., noinv = .true.,", ""),
                     (" 2 2 2 0 0 0", f" {N} {N} {N} 0 0 0"),
                     ("starting_magnetization(1) = 0.01, angle1(1) = 0.0,",
                      "starting_magnetization(1) = 0.01, angle1(1) = 54.7356103172, angle2(1) = 45.0,"),
                     ("starting_magnetization(2) = 0.01, angle1(2) = 0.0,",
                      "starting_magnetization(2) = 0.01, angle1(2) = 54.7356103172, angle2(2) = 45.0,"),
                     ("B_field(3) = 0.05", f"B_field(1) = {b:.12f}, B_field(2) = {b:.12f}, "
                                           f"B_field(3) = {b:.12f}")):
        assert old in text, old
        text = text.replace(old, new)
else:
    raise SystemExit(cell)
system = build_system(parse_pw_input(text))
pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
sym = system.symmetry_group()
t_rev = np.asarray(sym.t_rev_array())
print(f"{cell}: nsym {len(t_rev)}, t_rev {int(t_rev.sum())}, wedge nk {system.kpoints.nk}",
      flush=True)
for r, a in zip(sym.rotation_array(), t_rev):
    r = np.asarray(r, float)
    print(f"   op t_rev={a} det={int(round(np.linalg.det(r)))} trace={int(round(np.trace(r)))}")

store = HERE / f"{cell}-scf.npz"
if store.exists():
    scf = pickle.loads(np.load(store, allow_pickle=True)["scf"].item())
    print("SCF read from", store.name, flush=True)
else:
    t0 = time.time()
    full = run_scf(system, pseudos, conv_thr=1.0e-10, max_iterations=200)
    print(f"SCF {time.time() - t0:.0f} s, converged {full.converged}, iterations "
          f"{full.iterations}, E {full.total_energy:.10f}, m {full.magnetization_vector}, "
          f"homo {full.homo}, lumo {full.lumo}, cut gap {full.cut_gap}", flush=True)
    scf = types.SimpleNamespace(density=np.asarray(full.density),
                                magnetic_field=full.magnetic_field,
                                field_scale=full.field_scale)
    np.savez(store, scf=np.array(pickle.dumps(scf), dtype=object))
FIELD = dict(field=scf.magnetic_field, field_scale=scf.field_scale)
density = jnp.asarray(scf.density)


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
    w = run_conductivity(system, pseudos, density, **FIELD, **opts)
    raw = list(captured)
    h = run_conductivity(system, pseudos, density, **FIELD, kpoints=whole_k, **opts)
    W, H = np.asarray(w.sigma), np.asarray(h.sigma)
    print(f"== conductivity ({time.time() - t0:.0f} s), cut gap {w.band_cut_gap:.3e}/"
          f"{h.band_cut_gap:.3e}")
    print(f"  sigma all {rel(W, H):.3e}, symmetric {rel(sym_part(W), sym_part(H)):.3e}, "
          f"Hall (own scale) {rel(hall(W), hall(H)):.3e}; max|Hall|/max|sigma| "
          f"{np.max(np.abs(hall(H))) / np.max(np.abs(H)):.3e}")
    hi = np.asarray(h.frequencies) > 0.1
    for name, f in (("Re", np.real), ("Im", np.imag)):
        print(f"  {name} at w > 0.1 Ry: Hall {rel(f(hall(W[hi])), f(hall(H[hi]))):.3e}")
    # the Hall vector should lie along [111]
    hv = np.array([H[:, 1, 2] - H[:, 2, 1], H[:, 2, 0] - H[:, 0, 2], H[:, 0, 1] - H[:, 1, 0]]) / 2
    print(f"  Hall vector at w index 30 (whole): {np.round(hv[:, 30], 10)}")
    g, inter_raw, axes, image = raw[0]
    print(f"  group {g.order}, anti-unitary {int(np.sum(g.antiunitary))}")
    for name, value in (("uncompleted", inter_raw),
                        ("as unitary", as_unitary(g).average(inter_raw, axes)),
                        ("dropped", dropped(g).average(inter_raw, axes))):
        print(f"  control {name:12s}: all {rel(value, h.interband):.3e}, symmetric "
              f"{rel(sym_part(value), sym_part(h.interband)):.3e}, Hall "
              f"{rel(hall(value), hall(h.interband)):.3e}", flush=True)

if "metric" in what:
    from defuqumat.workflows.geometry import run_quantum_metric
    captured.clear()
    t0 = time.time()
    w = run_quantum_metric(system, pseudos, density, **FIELD, nbnd=NBND)
    raw = list(captured)
    h = run_quantum_metric(system, pseudos, density, **FIELD, nbnd=NBND, kpoints=whole_k)
    lw, lh = np.asarray(w.localization_tensor), np.asarray(h.localization_tensor)
    print(f"== quantum metric ({time.time() - t0:.0f} s): wedge vs whole {rel(lw, lh):.3e}")
    print(f"  whole:\n{np.round(lh, 9)}\n  off-diagonal xy (zero in cubic AlAs): "
          f"wedge {lw[0, 1]:.6e} whole {lh[0, 1]:.6e}")
    g, loc_raw, axes, image = raw[0]
    print(f"  control uncompleted {rel(loc_raw, lh):.3e}; dropped "
          f"{rel(dropped(g).average(loc_raw, axes), lh):.3e}", flush=True)

if "shg" in what:
    from defuqumat.response.shg import CHI2_AU_TO_PM_PER_V
    from defuqumat.workflows.shg import run_shg
    opts = dict(nbnd=NBND, window=0.6, nw=61, broadening=0.02)
    captured.clear()
    t0 = time.time()
    w = run_shg(system, pseudos, density, **FIELD, **opts)
    raw = list(captured)
    h = run_shg(system, pseudos, density, **FIELD, kpoints=whole_k, **opts)
    cw, ch = np.asarray(w.chi), np.asarray(h.chi)
    print(f"== SHG ({time.time() - t0:.0f} s): chi wedge vs whole {rel(cw, ch):.3e}, "
          f"cut gap {w.band_cut_gap:.3e}/{h.band_cut_gap:.3e}")
    hi = np.asarray(h.frequencies) > 0.1
    print(f"  Re at w > 0.1 {rel(np.real(cw[hi]), np.real(ch[hi])):.3e}, "
          f"Im at w > 0.1 {rel(np.imag(cw[hi]), np.imag(ch[hi])):.3e}")
    allowed = np.zeros((3, 3, 3), bool)
    for a, bb, c in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        allowed[a, bb, c] = True
    print(f"  whole max|chi| {np.max(np.abs(ch)):.4e}, max over Td-forbidden "
          f"{np.max(np.abs(ch[:, ~allowed])):.4e}; wedge vs whole on Td-forbidden (own scale) "
          f"{rel(cw[:, ~allowed], ch[:, ~allowed]):.3e}")
    print(f"  captured {len(raw)} averages")
    g, a_raw, axes, _ = raw[0]
    _, b_raw, _, _ = raw[1]
    print(f"  group {g.order}, anti-unitary {int(np.sum(g.antiunitary))}")
    scale = CHI2_AU_TO_PM_PER_V
    for name, value in (
        ("old real part per k", original(g, a_raw, axes).sum(axis=0)),
        ("A + iB over every operation", original(g, a_raw + 1j * b_raw, axes).sum(axis=0)),
        ("anti-unitary dropped", original(dropped(g), a_raw + 1j * b_raw, axes).sum(axis=0)),
        ("uncompleted", (a_raw + 1j * b_raw).sum(axis=0)),
    ):
        value = value * scale
        print(f"  control {name:28s}: {rel(value, ch):.3e}, Td-forbidden "
              f"{rel(value[:, ~allowed], ch[:, ~allowed]):.3e}", flush=True)
