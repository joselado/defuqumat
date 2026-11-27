"""The spinor projection of ni-rel-noncolin-nosym against projwfc.x's filproj."""
import re
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator
from defuqumat.projwfc.projections import atomic_projections, calculation_channels
from defuqumat.units import RY_TO_EV
from defuqumat.workflows.pdos import lowdin_charges

W = Path(defuqumat.__file__).resolve().parents[1]
GEN = W / "tests" / "data" / "qe"


def read_filproj(path):
    lines = path.read_text().splitlines()
    index = 0
    while True:
        parts = lines[index].split()
        if len(parts) == 3 and all(p.lstrip("-").isdigit() for p in parts):
            natomwfc, nk, nbnd = map(int, parts)
            break
        index += 1
    index += 2
    labels, proj = [], np.zeros((natomwfc, nbnd, nk))
    for column in range(natomwfc):
        labels.append(lines[index].split())
        index += 1
        for _ in range(nk * nbnd):
            ik, ibnd, value = lines[index].split()
            proj[column, int(ibnd) - 1, int(ik) - 1] = float(value)
            index += 1
    return labels, proj


labels, reference = read_filproj(GEN / "reference.ni-rel-noncolin.projwfc_up")
calc = Calculator.from_file(GEN / "ni-rel-noncolin-nosym.in",
                            pseudo_dir=W / "tests" / "data" / "pseudo", announce=False)
scf = calc.get_scf(conv_thr=1e-11, diago_full_acc=True, max_iterations=200)
print("energy", scf.total_energy)
calculation = calc.calculation
print("averaged:", calculation.pseudos[0].averaged_from is not None)
states = np.asarray(scf.wavefunctions)
states = states.reshape((1,) + states.shape[-3:])
projections = np.asarray(atomic_projections(calculation, states, symmetrize=False))
ours = np.transpose(projections[0], (1, 2, 0))  # (nwfc, nbnd, nk)
channels = calculation_channels(calculation)
print("columns ours", len(channels), "projwfc.x", len(labels))
mismatch = []
for label, ch in zip(labels, channels):
    # "<nwfc> <na> <atm> <els> <wfc> <l> <m> <s_z>"
    if (int(label[4]), int(label[5]), int(label[6]), float(label[7])) != (
            ch.wfc, ch.l, ch.m + 1, ch.s_z):
        mismatch.append((label, ch))
print("column mismatches", len(mismatch), mismatch[:3])
print("QE labels", [l[3] for l in labels[::2]][:12])
print("our labels", [c.label for c in channels][::2][:12])
print("shapes", ours.shape, reference.shape)
occ = np.asarray(scf.occupations).reshape(np.asarray(scf.occupations).shape[-2:])
occupied = int(np.count_nonzero(np.abs(occ).max(axis=0) > 1e-3 * np.abs(occ).max()))
print("occupied bands", occupied)
diff = np.abs(ours[:, :occupied] - reference[:, :occupied])
print(f"per band, occupied: max |diff| {diff.max():.2e}")
# multiplet sums (rule D4)
eig = np.asarray(scf.eigenvalues).reshape(-1, ours.shape[1])
worst = 0.0
for k in range(ours.shape[2]):
    e = eig[k, :occupied]
    groups, start = [], 0
    for b in range(1, occupied + 1):
        if b == occupied or e[b] - e[b - 1] > 1e-5:
            groups.append((start, b))
            start = b
    for a, b in groups:
        worst = max(worst, np.abs(ours[:, a:b, k].sum(1) - reference[:, a:b, k].sum(1)).max())
print(f"multiplet sums, occupied: max |diff| {worst:.2e}")
text = (GEN / "reference.projwfc.ni-rel-noncolin").read_text()
print(re.search(r"Lowdin Charges:.*?Spilling Parameter:\s*[\d.]+", text, re.S).group(0))
try:
    occupations = np.asarray(scf.occupations).reshape((1,) + occ.shape)
    charges = lowdin_charges(projections, occupations, channels,
                             calculation.system.structure.nat, float(calculation.nelec))
    print("ours total", charges.total, "spilling", charges.spilling)
    print("ours by spin", np.round(np.asarray(charges.charges_by_spin), 5))
except Exception as error:  # the signature is checked by hand if this fails
    print("lowdin_charges:", type(error).__name__, error)
