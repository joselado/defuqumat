"""Projections and Loewdin charges of ni-rel-lsda against projwfc.x."""
import sys
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat.io import read_pdos_file, read_projwfc_output
from defuqumat.io.pwin import read_pw_input
from defuqumat.projwfc.projections import atomic_projections
from defuqumat.pseudo import read_upf
from defuqumat.scf import run_scf
from defuqumat.scf.driver import Calculation
from defuqumat.system import build_system
from defuqumat.units import RY_TO_EV
from defuqumat.workflows.pdos import run_pdos
from defuqumat.projwfc.channels import L_LABELS

W = Path(defuqumat.__file__).resolve().parents[1]
GEN = W / "tests" / "data" / "qe"
stem = sys.argv[1] if len(sys.argv) > 1 else "ni-rel-lsda"
system = build_system(read_pw_input(GEN / f"{stem}.in"))
pseudos = tuple(read_upf(W / "tests" / "data" / "pseudo" / s.pseudo_file)
                for s in system.structure.species)
scf = run_scf(system, pseudos, conv_thr=1e-10, max_iterations=80, diago_full_acc=True)
reference = read_projwfc_output(GEN / f"reference.projwfc.{stem}")
energies_ev = read_pdos_file(GEN / f"reference.{stem}.pdos_tot")[0]
pdos, states = run_pdos(system, pseudos, scf, delta_e=0.05 / RY_TO_EV,
                        emin=energies_ev[0] / RY_TO_EV, emax=energies_ev[-1] / RY_TO_EV)
calculation = Calculation(system, pseudos)
print("calculation dataset is averaged:", calculation.pseudos[0].averaged_from is pseudos[0])
projections = atomic_projections(calculation, scf.wavefunctions)

print("columns", len(pdos.channels), "pw.x", reference.natomwfc)
bad = [(m.atom + 1, m.wfc, m.l, m.m + 1, t) for m, t in zip(pdos.channels, reference.states)
       if (m.atom + 1, m.wfc, m.l, m.m + 1) != (t["atom"], t["wfc"], t["l"], t["m"])]
print("column table mismatches", bad)
print("labels ours", [c.label for c in pdos.channels])

stacked = np.concatenate(list(np.transpose(projections, (0, 1, 3, 2))), axis=0)
print("shapes", stacked.shape, reference.projections.shape)
stacked = stacked[:, :-1]
theirs = reference.projections[:, :-1]
psi2 = reference.psi2[:, :-1]
printed = theirs > 0.0
print(f"projection max |diff| where printed {np.abs(stacked - theirs)[printed].max():.2e}; "
      f"max where not printed {stacked[~printed].max():.2e}; "
      f"|psi|^2 {np.abs(stacked.sum(axis=-1) - psi2).max():.2e} (listing rounds to 1e-3)")

charges = pdos.charges
by_spin = charges.charges_by_spin
for atom, block in reference.charges.items():
    print("atom", atom, "total ours", round(float(charges.total[atom - 1]), 5), "pw.x", block["total"])
    for l, letter in enumerate(L_LABELS[: by_spin.shape[2]]):
        if letter in block:
            print("  ", letter, round(float(by_spin[:, atom - 1, l].sum()), 5), block[letter])
    for spin, key in enumerate(("up", "down")):
        if key in block:
            for l, letter in enumerate(L_LABELS[: by_spin.shape[2]]):
                print("  ", key, letter, round(float(by_spin[spin, atom - 1, l]), 5),
                      block[key].get(letter))
print("spilling ours", round(float(charges.spilling), 5), "pw.x", reference.spilling)

for path in sorted(GEN.glob(f"reference.{stem}.pdos_atm*")):
    data = read_pdos_file(path)
    print(path.name, "columns", len(data) if isinstance(data, tuple) else np.shape(data))

# The curves, as test_pdos.py compares them.
import re as _re
top = float(np.min(np.atleast_3d(states.eigenvalues_by_spin)[..., -1])) * RY_TO_EV


def curve(mine, theirs, window):
    mine, theirs = mine[: theirs.size][window], theirs[window]
    return np.abs(mine - theirs).max() / max(theirs.max(), 1e-8)


energies, columns, _ = read_pdos_file(GEN / f"reference.{stem}.pdos_tot")
print("grid offset", np.abs(pdos.energies_ev[: energies.size] - energies).max())
window = energies <= top
nspin = pdos.nspin
dos = np.atleast_2d(pdos.total.dos)[:, : energies.size] / RY_TO_EV
summed = np.atleast_2d(pdos.summed)[:, : energies.size] / RY_TO_EV
worst = 0.0
for spin in range(nspin):
    worst = max(worst, curve(dos[spin], columns[spin], window),
                curve(summed[spin], columns[nspin + spin], window))
print(f"pdos_tot worst relative {worst:.4f} (test bound 0.02)")
worst = 0.0
for path in sorted(GEN.glob(f"reference.{stem}.pdos_atm*")):
    match = _re.search(r"pdos_atm#(\d+)\([^)]*\)_wfc#(\d+)", path.name)
    atom, wfc = int(match.group(1)), int(match.group(2))
    energies, columns, _ = read_pdos_file(path)
    window = energies <= top
    ldos = np.atleast_2d(pdos.select(atom=atom - 1, wfc=wfc))
    for spin in range(nspin):
        worst = max(worst, curve(ldos[spin] / RY_TO_EV, columns[spin], window))
    for m in range((columns.shape[0] - nspin) // nspin):
        mine = np.atleast_2d(pdos.select(atom=atom - 1, wfc=wfc, m=m))
        for spin in range(nspin):
            worst = max(worst, curve(mine[spin] / RY_TO_EV,
                                     columns[nspin + m * nspin + spin], window))
print(f"per-shell pdos worst relative {worst:.4f} (test bound 0.02)")
weights = np.asarray(states.kpoints.weights)
expected = float(np.einsum("skpb,k->", projections, weights))
counted = float(np.sum(pdos.integrated_by_spin[..., -1]))
print("sum rule", expected, counted, "spilling", float(pdos.charges.spilling))

# The per-m Loewdin charges and Bessel's inequality, as test_pdos.py asserts them.
from defuqumat.projwfc.channels import M_LABELS
lm_by_spin = charges.charges_lm_by_spin
worst = 0.0
for atom, printed in reference.charges.items():
    blocks = ([(spin, printed[key]) for spin, key in enumerate(("up", "down"))]
              if "up" in printed else [(0, printed)])
    for spin, block in blocks:
        for l in range(by_spin.shape[2]):
            for m, suffix in enumerate(M_LABELS[l][: 2 * l + 1]):
                label = f"{L_LABELS[l]}{suffix}"
                if label in block:
                    worst = max(worst, abs(float(lm_by_spin[spin, atom - 1, l, m]) - block[label]))
print(f"per-m Loewdin worst |diff| {worst:.2e} (test bound 1e-3)")
print("Bessel: max sum_p |proj|^2 =", float(np.asarray(projections).sum(axis=2).max()))
