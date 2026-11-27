import sys, numpy as np, xml.etree.ElementTree as ET
run = "/l/ladovj1/review/xxxiii3/runs/"
o = np.load(run + "ni-tight-kubler-ours.npz")
root = ET.parse(run + "ni-tight.save/data-file-schema.xml").getroot().find("output")
ks = root.find("band_structure").findall("ks_energies")
pk = np.array([[float(x) for x in e.find("k_point").text.split()] for e in ks])
pe = np.array([[float(x) for x in e.find("eigenvalues").text.split()] for e in ks]) * 2
ok, oe = o["k"], o["eig"]
# fcc, alat units: a1=(-1,0,1)/2, a2=(0,1,1)/2, a3=(-1,1,0)/2 (ibrav 2); crystal = k . a_i
A = np.array([[-1, 0, 1], [0, 1, 1], [-1, 1, 0]]) / 2.0
cr = lambda k: (k @ A.T)
def mod1(x): return x - np.round(x)
same_G, by_sym = 0, 0
ops = []
# the 48 cubic point operations as signed permutations
import itertools
for perm in itertools.permutations(range(3)):
    for s in itertools.product((1, -1), repeat=3):
        R = np.zeros((3, 3)); R[range(3), perm] = s; ops.append(R)
for i, kp in enumerate(pk):
    if np.min(np.linalg.norm(ok - kp, axis=1)) < 1e-8:
        continue
    d = np.abs(mod1(cr(ok) - cr(kp))).max(axis=1)
    if d.min() < 1e-8:
        same_G += 1; j = int(np.argmin(d)); print("k+G", kp, "->", ok[j], "max eig diff eV", np.abs(oe[j,:22]-pe[i,:22]).max()*13.6057); continue
    found, best = None, 1e9
    for R in ops:
        for t in (1, -1):
            d = np.abs(mod1(cr(ok) - cr(t * (R @ kp)))).max(axis=1)
            if d.min() < 1e-8:
                j = int(np.argmin(d)); g = np.abs(oe[j,:22]-pe[i,:22]).max()
                if g < best: best, found = g, (R, t, j)
    if found:
        R, t, j = found; by_sym += 1
        print("star", kp, "->", ok[j], "sign", t, "max eig diff eV", np.abs(oe[j,:22]-pe[i,:22]).max()*13.6057)
    else:
        print("UNMATCHED", kp)
print("same coordinates:", sum(np.min(np.linalg.norm(ok - kp, axis=1)) < 1e-8 for kp in pk), "k+G only:", same_G, "another star member:", by_sym)
