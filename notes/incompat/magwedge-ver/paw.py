"""Verifier, for Triton: the optical conductivity with its Hall part on a magnetic PAW wedge.

usage: paw.py <direction> [n1 n2 n3 [ecutwfc ecutrho]]
  direction: z or 110 (the moment of ni-tetragonal-relaxed-mae-paw.in, nosym taken out)
  grid: unshifted, default 4 4 3; the cutoffs default to the file's 75/480 Ry (a smaller pair
  is for a local smoke run only)

One SCF with symmetry on (conv_thr 1e-10, nbnd 44 so the cut gaps can be read), then
run_conductivity on the run's own magnetic wedge and on the whole unshifted grid passed as
kpoints=, both routes (frequency, window 0.6 Ry, nw 61, broadening 0.02 Ry, Drude on; and
the curvature), with the three controls of notes/incompat/magwedge.md (uncompleted,
anti-unitary taken as unitary, anti-unitary dropped) redone on the raw wedge sum.
"""
import sys
import time
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)

from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo.upf import read_upf
from defuqumat.scf.driver import run_scf
from defuqumat.system.builder import build_system
from defuqumat.system.kpoints import KPoints
from defuqumat.system.wedge import WedgeGroup
from defuqumat.workflows.conductivity import run_conductivity

ROOT = Path(defuqumat.__file__).resolve().parents[1]
CASES = ROOT / "tests" / "data" / "qe"
PSEUDO = ROOT / "tests" / "data" / "pseudo"
direction = sys.argv[1]
grid = tuple(int(n) for n in sys.argv[2:5]) if len(sys.argv) >= 5 else (4, 4, 3)

text = (CASES / "ni-tetragonal-relaxed-mae-paw.in").read_text()
if len(sys.argv) >= 7:
    text = text.replace("ecutwfc = 75.0, ecutrho = 480.0",
                        f"ecutwfc = {float(sys.argv[5])}, ecutrho = {float(sys.argv[6])}")
text = text.replace("nosym = .true.,", "nbnd = 44,").replace(
    "3 3 2 0 0 0", f"{grid[0]} {grid[1]} {grid[2]} 0 0 0")
if direction == "110":
    text = text.replace("angle1(1) = 0.0, angle2(1) = 0.0", "angle1(1) = 90.0, angle2(1) = 45.0")
elif direction != "z":
    raise SystemExit(direction)
assert "nosym" not in text and "nbnd = 44" in text
system = build_system(parse_pw_input(text))
pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
t_rev = np.asarray(system.symmetry_group().t_rev_array())
print(f"ni-paw-{direction} grid {grid}: nsym {len(t_rev)}, t_rev {int(t_rev.sum())}, "
      f"wedge nk {system.kpoints.nk}, nspin_mag {system.nspin_mag}", flush=True)

t0 = time.time()
scf = run_scf(system, pseudos, conv_thr=1.0e-10, max_iterations=200)
print(f"SCF {time.time() - t0:.0f} s, converged {scf.converged}, iterations {scf.iterations}, "
      f"E {scf.total_energy:.10f}, m {scf.magnetization_vector}, eF {scf.fermi_energy}",
      flush=True)
# The PAW one-centre terms reach the velocity only through the converged becsum.
becsum = tuple(getattr(scf, "becsum", ()) or ())
print(f"becsum: {len(becsum)} entries, shapes {[np.shape(b) for b in becsum]}, "
      f"max |becsum| {max(float(np.max(np.abs(np.asarray(b)))) for b in becsum):.4e}",
      flush=True)
assert len(becsum) > 0, "a PAW run with no becsum: the one-centre terms would be dropped"
e = np.asarray(scf.eigenvalues).reshape(-1, np.asarray(scf.eigenvalues).shape[-1])
gaps = {n: float(np.min(e[:, n] - e[:, n - 1])) for n in range(26, e.shape[1] - 1)}
nbnd = max(gaps, key=gaps.get)
print("cut gaps (nbnd: Ry):", {n: f"{g:.1e}" for n, g in gaps.items()}, "-> nbnd", nbnd,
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
whole = full_mesh(grid)
for method in ("frequency", "curvature"):
    # The PAW one-centre terms of the velocity need the converged becsum.
    opts = dict(nbnd=nbnd, broadening=0.02, fermi_energy=float(scf.fermi_energy),
                method=method, becsum=becsum)
    if method == "frequency":
        opts.update(window=0.6, nw=61)
    captured.clear()
    t0 = time.time()
    w = run_conductivity(system, pseudos, scf.density, **opts)
    raw = list(captured)
    t1 = time.time()
    h = run_conductivity(system, pseudos, scf.density, kpoints=whole, **opts)
    print(f"== {method}: wedge {t1 - t0:.0f} s, whole {time.time() - t1:.0f} s; cut gap "
          f"{w.band_cut_gap:.3e}/{h.band_cut_gap:.3e}; dropped pairs "
          f"{w.degenerate_pairs}/{h.degenerate_pairs}", flush=True)
    W, H = np.asarray(w.sigma), np.asarray(h.sigma)
    print(f"  sigma all {rel(W, H):.3e}; symmetric {rel(sym_part(W), sym_part(H)):.3e}; "
          f"Hall (own scale) {rel(hall(W), hall(H)):.3e}; max|Hall|/max|sigma| "
          f"{np.max(np.abs(hall(H))) / np.max(np.abs(H)):.3e}")
    if method == "frequency":
        hi = np.asarray(h.frequencies) > 0.1
        for name, f in (("Re", np.real), ("Im", np.imag)):
            print(f"  {name} at w > 0.1 Ry: symmetric "
                  f"{rel(f(sym_part(W[hi])), f(sym_part(H[hi]))):.3e}, Hall "
                  f"{rel(f(hall(W[hi])), f(hall(H[hi]))):.3e}")
        print(f"  plasma diagonal wedge {np.diag(w.plasma)} whole {np.diag(h.plasma)}")
    print("  hall_conductivity S/cm wedge\n", np.round(w.hall_conductivity, 4),
          "\n  whole\n", np.round(h.hall_conductivity, 4))
    g, inter_raw, axes, image = raw[0]
    print(f"  group {g.order}, anti-unitary {int(np.sum(g.antiunitary))}")
    for name, value in (("uncompleted", inter_raw),
                        ("anti-unitary as unitary", as_unitary(g).average(inter_raw, axes)),
                        ("anti-unitary dropped", dropped(g).average(inter_raw, axes))):
        print(f"  control {name:24s}: all {rel(value, h.interband):.3e}, symmetric "
              f"{rel(sym_part(value), sym_part(h.interband)):.3e}, Hall "
              f"{rel(hall(value), hall(h.interband)):.3e}", flush=True)
