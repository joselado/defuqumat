"""Adversarial static checks of average_pp (I123): transcription, memo, refusals."""
import gc
import sys
import weakref
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator
from defuqumat.pseudo.upf import read_upf
from defuqumat.pseudo.average import average_pp, datasets_for_run

W = Path(defuqumat.__file__).resolve().parents[1]
PD = W / "tests" / "data" / "pseudo"
S = Path(__file__).resolve().parent
FILES = ["Nb.rel-pbe-nc-sg15.UPF", "I.rel-pbe-nc-dojo.UPF", "Se.rel-pbe-nc-sg15.UPF",
         "Ni.rel-pbe-nc-dojo.UPF"]


def nums(node):
    return np.array([float(x.replace("D", "E")) for x in node.text.split()])


def xml_average(path):
    """Independent average straight from the XML: 2j+1 weights."""
    root = ET.fromstring(Path(path).read_bytes())
    nl = root.find("PP_NONLOCAL")
    betas = sorted([c for c in nl if c.tag.startswith("PP_BETA.")],
                   key=lambda c: int(c.tag.split(".")[1]))
    nb = len(betas)
    D = nums(nl.find("PP_DIJ")).reshape(nb, nb)
    so = root.find("PP_SPIN_ORB")
    rel = sorted([c for c in so if c.tag.startswith("PP_RELBETA.")],
                 key=lambda c: int(c.tag.split(".")[1]))
    ls = [int(c.attrib["lll"]) for c in rel]
    js = [float(c.attrib["jjj"]) for c in rel]
    out_beta, out_d = [], []
    i = 0
    while i < nb:
        l, j = ls[i], js[i]
        b = nums(betas[i])
        if l == 0:
            out_beta.append(b); out_d.append(D[i, i]); i += 1; continue
        l2, j2 = ls[i + 1], js[i + 1]
        assert l2 == l and abs(j2 - j) == 1.0
        b2 = nums(betas[i + 1])
        w1, w2 = (2 * j + 1) / (4 * l + 2), (2 * j2 + 1) / (4 * l + 2)
        dl = w1 * D[i, i] + w2 * D[i + 1, i + 1]
        out_beta.append(w1 * np.sqrt(D[i, i] / dl) * b + w2 * np.sqrt(D[i + 1, i + 1] / dl) * b2)
        out_d.append(dl)
        i += 2
    return out_beta, np.array(out_d), ls, js


def chi_average(raw):
    out = []
    i = 0
    orb = raw.orbitals
    while i < len(orb):
        o = orb[i]
        if o.l == 0:
            out.append(np.asarray(o.chi)); i += 1; continue
        o2 = orb[i + 1]
        w1, w2 = (2 * o.j + 1) / (4 * o.l + 2), (2 * o2.j + 1) / (4 * o.l + 2)
        out.append(w1 * np.asarray(o.chi) + w2 * np.asarray(o2.chi))
        i += 2
    return out


print("\n== 1. transcription against an independent XML average")
for name in FILES:
    raw = read_upf(PD / name)
    avg = average_pp(raw)
    b, d, ls, js = xml_average(PD / name)
    db = max(np.abs(np.asarray(p.beta)[: len(x)] - x).max() for p, x in zip(avg.projectors, b))
    lens = {(len(np.asarray(p.beta)), len(x)) for p, x in zip(avg.projectors, b)}
    dd = np.abs(np.diag(np.asarray(avg.dij)) - d).max()
    offd = np.abs(np.asarray(avg.dij) - np.diag(np.diag(np.asarray(avg.dij)))).max()
    chis = chi_average(raw)
    dc = max((np.abs(np.asarray(o.chi) - c).max() for o, c in zip(avg.orbitals, chis)), default=0.0)
    print(f"{name}: nbeta {raw.nbeta}->{avg.nbeta} (l={[p.l for p in avg.projectors]}), "
          f"|dbeta| {db:.2e}, |dD| {dd:.2e}, offdiag {offd:.1e}, nwfc {len(raw.orbitals)}->"
          f"{len(avg.orbitals)}, |dchi| {dc:.2e}, lens {lens}, kkbeta {raw.kkbeta}/{avg.kkbeta}, "
          f"has_so {avg.has_so}, occ {[round(o.occupation, 3) for o in avg.orbitals]} "
          f"(file {[round(o.occupation, 3) for o in raw.orbitals]}), "
          f"cutoffs file {[p.cutoff_index for p in raw.projectors]} avg {[p.cutoff_index for p in avg.projectors]}")

print("\n== 1b. j = l + 1/2 first in every pair (projectors and orbitals swapped)")
for name in FILES:
    raw = read_upf(PD / name)
    proj = list(raw.projectors)
    dij = np.array(raw.dij)
    perm = list(range(len(proj)))
    i = 0
    while i < len(proj):
        if proj[i].l == 0:
            i += 1; continue
        perm[i], perm[i + 1] = perm[i + 1], perm[i]
        i += 2
    proj_s = tuple(proj[k] for k in perm)
    dij_s = dij[np.ix_(perm, perm)]
    orb = list(raw.orbitals)
    operm = list(range(len(orb)))
    i = 0
    while i < len(orb):
        if orb[i].l == 0:
            i += 1; continue
        operm[i], operm[i + 1] = operm[i + 1], operm[i]
        i += 2
    swapped = replace(raw, projectors=proj_s, dij=dij_s, orbitals=tuple(orb[k] for k in operm))
    a, b = average_pp(raw), average_pp(swapped)
    db = max(np.abs(np.asarray(p.beta) - np.asarray(q.beta)).max() for p, q in zip(a.projectors, b.projectors))
    dd = np.abs(np.asarray(a.dij) - np.asarray(b.dij)).max()
    dc = max((np.abs(np.asarray(p.chi) - np.asarray(q.chi)).max() for p, q in zip(a.orbitals, b.orbitals)), default=0.0)
    print(f"{name}: swapped order |dbeta| {db:.1e} |dD| {dd:.1e} |dchi| {dc:.1e}")

print("\n== 2. memoisation: does the cache pin the key (no id reuse possible)?")
raw = read_upf(PD / "I.rel-pbe-nc-dojo.UPF")
ref = weakref.ref(raw)
rid = id(raw)
avg = average_pp(raw)
avg_ref = weakref.ref(avg)
del raw, avg
gc.collect()
print("file dataset alive after del+gc:", ref() is not None, "; averaged alive:", avg_ref() is not None)
print("average_pp cache info:", average_pp.cache_info())
# The id-reuse attack: a new dataset at the same address (only possible if the key died)
fresh = [read_upf(PD / "I.rel-pbe-nc-dojo.UPF") for _ in range(20)]
hits = [f for f in fresh if id(f) == rid]
print("new datasets reusing the old id:", len(hits))
for f in fresh:
    a = average_pp(f)
    assert a.averaged_from is f, "cache returned another dataset's average"
print("each fresh dataset's average points back to itself: True")
del fresh
gc.collect()
print("cache size now (pinned forever):", average_pp.cache_info().currsize)

print("\n== 2b. a replace() copy of an averaged dataset is thrown away")
calc = Calculator.from_file(S / "se-nosoc-tiny.in", announce=False)
a = calc.pseudos[0]
mod = replace(a, vloc=np.asarray(a.vloc) * 1.01)
out = datasets_for_run(calc.system, (mod,))
print("datasets_for_run(modified copy) is the copy:", out[0] is mod,
      "; is the original averaged:", out[0] is a)

print("\n== 3. refusals through Calculation / Calculator")
for case in ["i2-us-nosoc", "i2-paw-nosoc", "i2-u", "se-mixed-u"]:
    try:
        c = Calculator.from_file(S / f"{case}.in", announce=False)
        print(f"{case}: Calculator built; pseudos has_so {[p.has_so for p in c.pseudos]}, "
              f"nbeta {[p.nbeta for p in c.pseudos]}")
    except Exception as e:  # noqa: BLE001
        print(f"{case}: Calculator raised {type(e).__name__}: {str(e)[:160]}")
        continue
    try:
        est = c.estimate()
        print(f"   estimate() ran: {type(est).__name__}")
    except Exception as e:  # noqa: BLE001
        print(f"   estimate() raised {type(e).__name__}: {str(e)[:160]}")
    try:
        c.calculation
        print("   calculation BUILT (no refusal!)")
    except Exception as e:  # noqa: BLE001
        print(f"   calculation raised {type(e).__name__}: {str(e)[:200]}")

print("\n== 3b. the constructed refusals through average_pp")
raw = read_upf(PD / "Se.rel-pbe-nc-sg15.UPF")
d = np.array(raw.dij)
d2 = d.copy(); d2[2, 4] = d2[4, 2] = 1e-3
d3 = d.copy(); d3[2, 2] = -abs(d3[2, 2]) * 10; d3[3, 3] = abs(d3[3, 3])
p = list(raw.projectors); p[3], p[4] = p[4], p[3]
for label, ds in [("non-diagonal D", replace(raw, dij=d2)),
                  ("negative ratio", replace(raw, dij=d3)),
                  ("non-adjacent", replace(raw, projectors=tuple(p),
                                            dij=d[np.ix_([0, 1, 2, 4, 3, 5, 6, 7, 8, 9], [0, 1, 2, 4, 3, 5, 6, 7, 8, 9])]))]:
    try:
        average_pp(ds)
        print(f"{label}: NOT refused")
    except Exception as e:  # noqa: BLE001
        print(f"{label}: {type(e).__name__}: {str(e)[:140]}")
print("Se D diag", np.diag(d))
