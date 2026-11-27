"""OPEN.md Part XXXIII item 3: a magnetic spin-orbit state against pw.x.

Modes:

* ``pw <cell> <tag>``: writes ``<tag>.in`` and runs pw.x on it (serial), from the
  run directory ``RUN``. pw.x's XML has the eigenvalues in Hartree to full precision.
* ``ours <cell> <tag> <noncollinear_gga>``: this code on the same text, saves
  ``<tag>-ours.npz`` (eigenvalues in Ry, k in 2 pi/alat, moments, energy).
* ``compare <pwtag> <ourtag>``: eigenvalues k by k (matched by coordinates),
  the totals and the moments.

Cells: ``ni`` is tests/data/wannier/ni-soc/ni.scf (fcc Ni, Ni.rel-pbe-nc-dojo,
45 Ry, mv 0.02, moment along z, 6x6x6, lspinorb). Variants by suffix:
``ni-lda`` (input_dft = 'pz'), ``ni-nosoc`` (lspinorb = .false.), ``ni-x``
(the moment along x), ``ni-nosym`` (nosym, noinv, 4x4x4).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PSEUDO = ROOT / "tests" / "data" / "pseudo"
RUN = Path(os.environ.get("XXXIII3_RUN", HERE / "runs"))
PWX = os.environ.get("PWX", "/l/ladovj1/qe-7.5/bin/pw.x")


def cell_text(cell: str) -> str:
    if cell.split("-")[0] == "co":
        # hcp Co, Co.rel-pbe-nd-rrkjus (ultrasoft, fully relativistic), 25/200 Ry,
        # 3x3x2, the moment along c (I17's magnetic cell).
        text = (ROOT / "tests" / "data" / "qe" / "co-hcp-soc-z.in").read_text()
        text = text.replace("calculation = 'scf'",
                            f"calculation = 'scf', prefix = 'co', outdir = './', pseudo_dir = '{PSEUDO}/'")
    else:
        text = (ROOT / "tests" / "data" / "wannier" / "ni-soc" / "ni.scf").read_text()
        text = text.replace("pseudo_dir = '../../pseudo/'", f"pseudo_dir = '{PSEUDO}/'")
    parts = cell.split("-")[1:]
    for p in parts:
        if p == "lda":
            text = text.replace("lspinorb = .true.,", "lspinorb = .true., input_dft = 'pz',")
        elif p == "nosoc":
            text = text.replace("lspinorb = .true.", "lspinorb = .false.")
        elif p == "x":
            text = text.replace("angle1(1) = 0.0", "angle1(1) = 90.0, angle2(1) = 0.0")
        elif p == "tight":
            text = re.sub(r"conv_thr = [0-9.eEdD+-]+", "conv_thr = 1.0d-13", text)
        elif p == "nosym":
            text = text.replace("degauss = 0.02,", "degauss = 0.02, nosym = .true., noinv = .true.,")
            text = text.replace(" 6 6 6 0 0 0", " 4 4 4 0 0 0")
        else:
            raise SystemExit(f"unknown variant {p!r}")
    return text


def pw(cell: str, tag: str) -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    text = cell_text(cell).replace("prefix = 'ni'", f"prefix = '{tag}'").replace(
        "prefix = 'co'", f"prefix = '{tag}'").replace(
        "outdir = './'", f"outdir = '{RUN}/'")
    (RUN / f"{tag}.in").write_text(text)
    start = time.perf_counter()
    with open(RUN / f"{tag}.out", "w") as out:
        subprocess.run([PWX, "-in", str(RUN / f"{tag}.in")], stdout=out, check=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1"})
    print(f"pw.x {tag}: {time.perf_counter() - start:.0f} s", flush=True)


def ours(cell: str, tag: str, gga: str) -> None:
    import defuqumat
    print("defuqumat:", defuqumat.__file__, flush=True)
    from defuqumat.io.pwin import parse_pw_input
    from defuqumat.pseudo import read_upf
    from defuqumat.scf import run_scf
    from defuqumat.system import build_system

    text = cell_text(cell).replace("noncolin = .true.,",
                                   f"noncolin = .true., noncollinear_gga = '{gga}',")
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    electrons = parse_pw_input(text).namelists.get("electrons", {})
    conv_thr = float(str(electrons.get("conv_thr", "1e-6")).replace("d", "e"))
    beta = float(electrons.get("mixing_beta", 0.7))
    print(f"conv_thr {conv_thr:.1e}, mixing_beta {beta}", flush=True)
    start = time.perf_counter()
    r = run_scf(system, pseudos, conv_thr=conv_thr, mixing_beta=beta, max_iterations=200)
    wall = time.perf_counter() - start
    RUN.mkdir(parents=True, exist_ok=True)
    np.savez(RUN / f"{tag}-ours.npz", eig=np.asarray(r.eigenvalues),
             k=np.asarray(system.kpoints.coords), w=np.asarray(system.kpoints.weights),
             energy=r.total_energy, mvec=np.asarray(r.magnetization_vector, dtype=float),
             absm=float(r.absolute_magnetization), site=np.asarray(r.site_moments, dtype=float),
             iterations=r.iterations, accuracy=r.accuracy)
    print(f"ours {tag} ({gga}): converged {r.converged} in {r.iterations}, E {r.total_energy:.10f} Ry, "
          f"m {np.asarray(r.magnetization_vector, dtype=float)}, |m| {float(r.absolute_magnetization):.8f}, "
          f"nk {len(system.kpoints.weights)}, {wall:.0f} s", flush=True)


def read_pw(tag: str):
    root = ET.parse(RUN / f"{tag}.save" / "data-file-schema.xml").getroot()
    out = root.find("output")
    alat = float(out.find("atomic_structure").get("alat"))
    ks = out.find("band_structure").findall("ks_energies")
    k = np.array([[float(x) for x in e.find("k_point").text.split()] for e in ks])
    eig = np.array([[float(x) for x in e.find("eigenvalues").text.split()] for e in ks]) * 2.0
    etot = float(out.find("total_energy").find("etot").text) * 2.0
    mag = out.find("magnetization")
    tot = [float(x) for x in mag.find("total_vec").text.split()] if mag.find("total_vec") is not None else None
    absm = float(mag.find("absolute").text)
    text = (RUN / f"{tag}.out").read_text()
    blocks = re.findall(r"convergence has been achieved in\s+(\d+)", text)
    return {"k": k, "eig": eig, "energy": etot, "mvec": tot, "absm": absm,
            "iterations": blocks, "alat": alat}


def compare(pwtag: str, ourtag: str) -> None:
    p = read_pw(pwtag)
    o = np.load(RUN / f"{ourtag}-ours.npz")
    ok, oe = o["k"], o["eig"]
    # The two wedges of a magnetic group can hold different members of one star
    # (I17), so a pw.x point is matched to our point of the same length whose
    # eigenvalues are closest; star members have equal eigenvalues, and a wrong
    # match reads far above the differences looked for here.
    nb = min(oe.shape[1], p["eig"].shape[1])
    order, exact = [], 0
    for kp, ep in zip(p["k"], p["eig"]):
        d = np.abs(np.linalg.norm(ok, axis=1) - np.linalg.norm(kp))
        cand = np.flatnonzero(d < 1e-8)
        assert len(cand), kp
        j = int(cand[np.argmin([np.max(np.abs(oe[c, :nb - 4] - ep[:nb - 4])) for c in cand])])
        same = np.flatnonzero(np.linalg.norm(ok - kp, axis=1) < 1e-8)
        if len(same):
            j = int(same[0])
            exact += 1
        order.append(j)
    print(f"  matched {len(order)} points, {exact} at the same coordinates, "
          f"{len(set(order))} distinct")
    oe = oe[order]
    # the converged bands: drop the top four of the smaller set (Davidson's spare bands)
    nb = nb - 4
    diff = (oe[:, :nb] - p["eig"][:, :nb]) * 13.605693122994
    print(f"{ourtag} against {pwtag}: nk {len(order)}, bands {nb}")
    print(f"  dE total {float(o['energy']) - p['energy']:.3e} Ry (ours {float(o['energy']):.10f}, "
          f"pw.x {p['energy']:.10f})")
    print(f"  eigenvalues (eV): max |d| {np.max(np.abs(diff)):.3e}, median |d| {np.median(np.abs(diff)):.3e}, "
          f"mean d {np.mean(diff):.3e}")
    print(f"  |m| ours {float(o['absm']):.8f} pw.x {p['absm']:.8f}; m ours {o['mvec']} pw.x {p['mvec']}")
    same = np.array([np.linalg.norm(ok[j] - kp) < 1e-8 for j, kp in zip(order, p["k"])])
    if same.any():
        ds = diff[same]
        print(f"  at the {same.sum()} points with the same coordinates: max |d| {np.max(np.abs(ds)):.3e}, "
              f"median |d| {np.median(np.abs(ds)):.3e}, mean d {np.mean(ds):.3e}")
    worst = np.unravel_index(np.argmax(np.abs(diff)), diff.shape)
    print(f"  worst at k {p['k'][worst[0]]}, band {worst[1]}: {diff[worst]:.3e} eV")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "pw":
        pw(sys.argv[2], sys.argv[3])
    elif mode == "ours":
        ours(sys.argv[2], sys.argv[3], sys.argv[4])
    elif mode == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(mode)
