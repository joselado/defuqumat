"""The optical conductivity on a magnetic wedge against the whole grid.

usage: cond.py <cell> [ecutwfc]
  cell: ni-z, ni-110 (ni-soc-nosym.in without nosym, moment along z / [110]),
        co-z (co-tetragonal-relaxed-mae-z.in without nosym, ultrasoft),
        alas-b (alas-magnetoelectric.in without nosym/noinv, 4x4x4, B along z)
"""
import sys
import time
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
from defuqumat.system import wedge as wedge_module
from defuqumat.system.wedge import WedgeGroup
from defuqumat.workflows.conductivity import run_conductivity

ROOT = Path(defuqumat.__file__).resolve().parents[1]
CASES = ROOT / "tests" / "data" / "qe"
PSEUDO = ROOT / "tests" / "data" / "pseudo"

cell = sys.argv[1]
ecut = float(sys.argv[2]) if len(sys.argv) > 2 else None


def text_of(cell):
    if cell.startswith("ni"):
        text = (CASES / "ni-soc-nosym.in").read_text().replace(" nosym = .true.,", "")
        if cell == "ni-110":
            text = text.replace("angle1(1) = 0.0", "angle1(1) = 90.0, angle2(1) = 45.0")
        if ecut:
            text = text.replace("ecutwfc = 60.0", f"ecutwfc = {ecut}")
        return text, 4, dict(nbnd=36, window=0.6, nw=61, broadening=0.02)
    if cell == "co-z":
        text = (CASES / "co-tetragonal-relaxed-mae-z.in").read_text().replace(
            "nosym = .true.,", "")
        return text, (3, 3, 2), dict(nbnd=20, window=0.6, nw=61, broadening=0.02)
    if cell == "fe-col":
        text = (CASES / "fe-bcc-sfac.in").read_text().replace(" 8 8 8 0 0 0", " 4 4 4 0 0 0")
        return text, 4, dict(nbnd=16, window=0.6, nw=61, broadening=0.02)
    if cell == "alas-b":
        text = (CASES / "alas-magnetoelectric.in").read_text().replace(
            "nosym = .true., noinv = .true.,", "").replace(" 2 2 2 0 0 0", " 4 4 4 0 0 0")
        return text, 4, dict(nbnd=16, window=0.8, nw=61, broadening=0.02)
    raise SystemExit(f"unknown cell {cell}")


def full_mesh(system, n):
    n = (n,) * 3 if np.isscalar(n) else tuple(n)
    axes = [np.arange(m) / m for m in n]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return KPoints.from_crystal(points, np.full(len(points), 1.0 / len(points)),
                                system.cell, precision=system.kpoints.precision)


text, grid, options = text_of(cell)
system = build_system(parse_pw_input(text))
pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
sym = system.symmetry_group()
t_rev = np.asarray(sym.t_rev_array())
print(f"{cell}: ecutwfc {system.ecutwfc if hasattr(system, 'ecutwfc') else '?'}, "
      f"nsym {len(t_rev)}, t_rev {int(t_rev.sum())}, wedge nk {system.kpoints.nk}", flush=True)

import types
store = Path(__file__).resolve().parent / f"{cell}-{ecut or 'file'}-scf.npz"
if store.exists():
    saved = np.load(store, allow_pickle=True)
    scf = types.SimpleNamespace(density=jnp.asarray(saved["density"]),
                                fermi_energy=saved["fermi"].item())
    print(f"SCF read from {store.name}: eF {scf.fermi_energy}", flush=True)
else:
    t0 = time.time()
    scf = run_scf(system, pseudos, conv_thr=1.0e-10, max_iterations=200)
    print(f"SCF {time.time() - t0:.0f} s, converged {scf.converged}, iterations "
          f"{scf.iterations}, E {scf.total_energy:.10f}, "
          f"m {scf.magnetization_vector}, |m| {scf.absolute_magnetization}, "
          f"eF {scf.fermi_energy}, homo {scf.homo}, lumo {scf.lumo}", flush=True)
    np.savez(store, density=np.asarray(scf.density),
             fermi=np.array(scf.fermi_energy, dtype=object))

fermi = scf.fermi_energy
captured = []
original = WedgeGroup.average


def recording(self, tensor, axes, antiunitary_image=None):
    captured.append((self, np.array(tensor), axes, antiunitary_image))
    return original(self, tensor, axes, antiunitary_image)


WedgeGroup.average = recording

kwargs = dict(options)
if fermi is not None:
    kwargs["fermi_energy"] = float(fermi)
results = {}
for method in ("frequency", "curvature"):
    extra = dict(kwargs)
    if method == "curvature":
        extra = {k: v for k, v in extra.items() if k not in ("window", "nw")}
    captured.clear()
    t0 = time.time()
    w = run_conductivity(system, pseudos, scf.density, method=method, **extra)
    raw = list(captured)
    t1 = time.time()
    h = run_conductivity(system, pseudos, scf.density, method=method,
                         kpoints=full_mesh(system, grid), **extra)
    print(f"[{method}] wedge {t1 - t0:.0f} s, whole {time.time() - t1:.0f} s; "
          f"cut gap wedge {w.band_cut_gap:.3e} whole {h.band_cut_gap:.3e}; "
          f"dropped pairs {w.degenerate_pairs} / {h.degenerate_pairs}", flush=True)
    results[method] = (w, h, raw)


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


for method, (w, h, raw) in results.items():
    print(f"== {method}")
    print(f"  sigma (all components)  wedge vs whole: {rel(w.sigma, h.sigma):.3e}")
    print(f"  interband               wedge vs whole: {rel(w.interband, h.interband):.3e}")
    print(f"  symmetric part          wedge vs whole: {rel(sym_part(w.sigma), sym_part(h.sigma)):.3e}")
    print(f"  Hall part (own scale)   wedge vs whole: {rel(hall(w.sigma), hall(h.sigma)):.3e}")
    print(f"  max|Hall| / max|sigma| on the whole grid: "
          f"{np.max(np.abs(hall(h.sigma))) / np.max(np.abs(h.sigma)):.3e}")
    print(f"  hall_conductivity S/cm wedge:\n{np.round(w.hall_conductivity, 4)}\n  whole:\n"
          f"{np.round(h.hall_conductivity, 4)}")
    if w.plasma is not None and h.plasma is not None:
        print(f"  plasma tensor diagonal wedge vs whole: "
              f"{rel(np.diag(w.plasma), np.diag(h.plasma)):.3e} (diag {np.diag(h.plasma)})")
    # residue components: xz, yz for a moment along z
    full = np.asarray(h.sigma)
    print(f"  whole |sigma_xz|, |sigma_yz| max: {np.max(np.abs(full[:, 0, 2])):.3e}, "
          f"{np.max(np.abs(full[:, 1, 2])):.3e}; |sigma_xy| max {np.max(np.abs(full[:, 0, 1])):.3e}; "
          f"|sigma_xx| max {np.max(np.abs(full[:, 0, 0])):.3e}")
    # controls, from the raw wedge sum of the interband tensor
    group, inter_raw, axes, image = raw[0]
    print(f"  group order {group.order}, anti-unitary {int(np.sum(group.antiunitary))}")
    inter_volume = np.asarray(w.interband)
    again = group.average(inter_raw, axes, image)
    print(f"  re-completed raw interband vs code's wedge: {rel(again, inter_volume):.3e}")
    for name, value in (
        ("uncompleted", inter_raw),
        ("anti-unitary as unitary", as_unitary(group).average(inter_raw, axes)),
        ("anti-unitary dropped", dropped(group).average(inter_raw, axes)),
    ):
        print(f"  control {name:26s}: all {rel(value, h.interband):.3e}, "
              f"symmetric {rel(sym_part(value), sym_part(h.interband)):.3e}, "
              f"Hall {rel(hall(value), hall(h.interband)):.3e}")
    if len(raw) > 1:
        g2, plasma_raw, axes2, image2 = raw[1]
        print(f"  raw plasma uncompleted vs whole plasma (scale only): "
              f"{np.max(np.abs(plasma_raw)):.4e}")
