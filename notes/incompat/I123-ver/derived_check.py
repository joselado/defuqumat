"""Derived calculators across lspinorb (I123): identity of the datasets and the SCF energy."""
import time
from pathlib import Path

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator
from defuqumat.io import read_qe_output

S = Path(__file__).resolve().parent
CT = 1e-12


def energy(calc, label, ref=None):
    t0 = time.perf_counter()
    scf = calc.get_scf(conv_thr=CT, max_iterations=200)
    p = calc.pseudos[0]
    line = (f"{label:<42} nspin {calc.system.nspin} lspinorb {bool(calc.system.lspinorb)} "
            f"nbeta {p.nbeta} has_so {p.has_so}  E {scf.total_energy:.10f}"
            f"  ({time.perf_counter() - t0:.0f} s, conv {scf.converged})")
    if ref is not None:
        line += f"  - pw.x {scf.total_energy - ref:.2e}"
    print(line, flush=True)
    return scf.total_energy


pw = {c: read_qe_output(S / f"{c}.out").total_energy
      for c in ("se-nosoc-tiny", "se-soc-tiny", "se-nc-nosoc-tiny")}

c1 = Calculator.from_file(S / "se-nosoc-tiny.in", announce=False)
file_ds = c1.pseudos[0].averaged_from
e1 = energy(c1, "fresh, nspin 1, no lspinorb", pw["se-nosoc-tiny"])

c2 = c1.with_spin(4, lspinorb=True)
print("derived(no soc -> soc) dataset is the file's:", c2.pseudos[0] is file_ds)
e2 = energy(c2, "derived from nspin 1, lspinorb", pw["se-soc-tiny"])

c3 = Calculator.from_file(S / "se-soc-tiny.in", announce=False)
print("fresh soc dataset nbeta", c3.pseudos[0].nbeta, "is a separate read:", c3.pseudos[0] is not file_ds)
e3 = energy(c3, "fresh, lspinorb", pw["se-soc-tiny"])
print(f"derived soc - fresh soc: {e2 - e3:.2e} Ry")

c4 = c3.with_spin(1, lspinorb=False)
print("derived(soc -> no soc) dataset is averaged:", not c4.pseudos[0].has_so,
      "; averaged_from is the fresh soc file's:", c4.pseudos[0].averaged_from is c3.pseudos[0])
e4 = energy(c4, "derived from lspinorb, nspin 1", pw["se-nosoc-tiny"])
print(f"derived no-soc - fresh no-soc: {e4 - e1:.2e} Ry")

c5 = c1.with_spin(4)
print("derived(nspin 1 -> nspin 4, no lspinorb) dataset is c1's averaged:", c5.pseudos[0] is c1.pseudos[0])
e5 = energy(c5, "derived nspin 4 without lspinorb", pw["se-nc-nosoc-tiny"])
print(f"nspin 4 no-soc - nspin 1: {e5 - e1:.2e} Ry")

c6 = c2.with_spin(4, lspinorb=False)
print("derived(soc -> nspin 4 no soc) dataset averaged:", not c6.pseudos[0].has_so,
      "; same object as c1's:", c6.pseudos[0] is c1.pseudos[0])
e6 = energy(c6, "derived soc -> nspin 4, no lspinorb", pw["se-nc-nosoc-tiny"])
print(f"that - nspin 1: {e6 - e1:.2e} Ry")
