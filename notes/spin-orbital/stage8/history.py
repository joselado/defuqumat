"""Stage 8a: does a displaced run's energy depend on where its SCF started?

State m at 2x2x2, conv_thr 1e-12. The centre from the raw seed; the same geometry
again as a child of the centre (h = 0); h = 0.01 from the centre, and h = 0.01 from
the run at h = 0.005. If the energy of one geometry moves with its start by the
1e-7 Ry of the scan, the scatter is in which nearby state each run ends in.
"""
import numpy as np

from stage8_common import AXES, feo, load_orbitals, seed_per_iron

orb = load_orbitals()
n = AXES["[11-2]"]
calc = feo()
centre = calc.get_scf(starting_ns=seed_per_iron(calc, [orb["egp"], orb["a1g"]]),
                      conv_thr=1e-12, max_iterations=300)
positions = np.asarray(calc.system.structure.positions)


def at(parent, h):
    moved = positions.copy()
    moved[0] += h * n
    moved[1] -= h * n
    child = parent.with_positions(moved)
    result = child.get_scf(conv_thr=1e-12, max_iterations=300)
    return child, result


def report(label, result, reference):
    d = np.linalg.norm(np.asarray(result.ns) - np.asarray(reference.ns))
    print(f"{label}: E = {result.total_energy:.10f} Ry, {result.iterations} it, "
          f"|ns - ns_ref| {d:.2e}", flush=True)


report("centre, from the seed", centre, centre)
same, r0 = at(calc, 0.0)
report("h = 0 from the centre", r0, centre)
c1, r1 = at(calc, 0.01)
report("h = 0.01 from the centre", r1, r1)
c05, r05 = at(calc, 0.005)
_, r1b = at(c05, 0.01)
report("h = 0.01 from h = 0.005", r1b, r1)
print(f"dE (two starts at h = 0.01) = {r1b.total_energy - r1.total_energy:+.2e} Ry", flush=True)
