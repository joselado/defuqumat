"""I131: the tables of the record from the harness output (no SCF, host only).

``python table.py <out-with-U> [<out-without-U>]`` prints the xi = 0 identity,
the anisotropy E(x) - E(z) by the force theorem (band and free energy) and by
the relaxed totals at each soc_scale with the exponent between neighbours, and
how far each relaxed ns is from the leg's ns turned onto its direction.
"""
import glob
import json
import os
import sys

import numpy as np

RY_UEV = 13.605693122994e6


def load(out, name):
    path = os.path.join(out, name)
    return json.load(open(path)) if os.path.exists(path) else None


def identity(out):
    for arm in ("turned", "copied"):
        rec = load(out, f"identity-{arm}.json")
        if rec is None:
            continue
        leg = rec["leg_band"]
        print(f"identity, {arm}: leg band {leg:.12f} Ry")
        for label, v in rec["single"].items():
            print(f"  {label:>4}: band - leg = {v['band'] - leg:+.3e}  free {v['free']:.12f}")
        scan = np.array(rec["scan_band"])
        print(f"  scan (z, x, y, 111) band - leg: {np.array2string(scan - leg, precision=3)}")


def scaling(out):
    rows = []
    for path in sorted(glob.glob(os.path.join(out, "ft-*-turned.json"))):
        ft = json.load(open(path))
        s = ft["soc_scale"]
        rz, rx = load(out, f"relaxed-{s:g}-z.json"), load(out, f"relaxed-{s:g}-x.json")
        copied = load(out, f"ft-{s:g}-copied.json")
        rel = None if rz is None or rx is None else rx["total_energy"] - rz["total_energy"]
        band = ft["band"][1] - ft["band"][0]
        free = ft["free"][1] - ft["free"][0]
        cop = None if copied is None else copied["free"][1] - copied["free"][0]
        drift = None if rx is None else float(np.degrees(np.arccos(
            np.clip(np.dot(rx["moment"], (1, 0, 0)) / np.linalg.norm(rx["moment"]), -1, 1))))
        rows.append((s, band, free, rel, cop, drift))
    rows.sort(reverse=True)
    print("s, FT band, FT free, relaxed, copied-ns FT free (micro-eV), drift of x (deg)")
    for s, band, free, rel, cop, drift in rows:
        f = lambda v: "   n/a" if v is None else f"{v * RY_UEV:9.3f}"  # noqa: E731
        print(f"{s:5.2f} {f(band)} {f(free)} {f(rel)} {f(cop)}  {drift}")
    for i in range(len(rows) - 1):
        (s1, b1, f1, r1, *_), (s2, b2, f2, r2, *_) = rows[i], rows[i + 1]
        p = lambda a, b: np.log(abs(a / b)) / np.log(s1 / s2) if a and b else None  # noqa: E731
        print(f"exponent {s1:g}->{s2:g}: band {p(b1, b2)}, free {p(f1, f2)}, "
              f"relaxed {p(r1, r2) if r1 is not None and r2 is not None else None}")


def ns_distance(out):
    from defuqumat.workflows.anisotropy import _turned_ns
    leg = np.load(os.path.join(out, "leg.npz"))
    if leg["ns"].ndim != 4:
        return
    for path in sorted(glob.glob(os.path.join(out, "relaxed-*.npz"))):
        tag = os.path.basename(path)[:-4]
        d = (1, 0, 0) if tag.endswith("-x") else (0, 0, 1)
        ref = _turned_ns(leg["ns"], leg["density"], d)
        ns = np.load(path)["ns"]
        print(f"{tag}: |ns - R ns_leg|_max = {np.max(np.abs(ns - ref)):.3e}")


for out in sys.argv[1:]:
    print("==", out)
    identity(out)
    scaling(out)
    ns_distance(out)
