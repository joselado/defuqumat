"""Why the optimised tetrahedra on a spiral's wedge differ per orbital from the whole grid.

Usage: tetrahedra.py <worktree> <zigzag|zigzag60|fcc-si|helix>

Two hypotheses, each with a reading that the other would not give.

* Rule D4: inside a degenerate multiplet the band weights depend on the basis
  the eigensolver left, and the tetrahedra interpolate them band by band. Then
  the count of degenerate pairs below the window top is nonzero where the
  wedge misses, and averaging the weights over each multiplet on both sides
  closes the gap.
* The mesh: the tetrahedra of the grid are not mapped onto each other by the
  group, so star-averaged weights interpolate to another integral. Then the
  whole grid with the group average applied at every point (the wedge's own
  weights, put on every corner) gives the wedge's curve, and the miss stays
  after the multiplet average.
"""
import copy
import sys
from pathlib import Path

import numpy as np

sys.argv = [sys.argv[0], sys.argv[1], "wedge", sys.argv[2]]
source = (Path(sys.argv[1]) / "notes/incompat/pdos-spiral-soc-harness/identities.py").read_text()
exec(source.split('if __name__ == "__main__":')[0])
from defuqumat.workflows import pdos as pdos_module  # noqa: E402

case = sys.argv[3]
text = {"zigzag": zigzag_text(), "zigzag60": zigzag_text("60.0"),
        "fcc-si": fcc_si_text(), "helix": helix_text()}[case]
cw, ew, pw, ww, _ = solve_at_start(text)
cf, ef, pf, wf, _ = solve_at_start(nosym(text))
top = window_top([ew, ef], 0.05)
emin = min(ew.min(), ef.min()) - 0.1
for label, e in (("wedge", ew), ("whole", ef)):
    gaps = np.diff(np.asarray(e)[0], axis=-1)
    below = np.asarray(e)[0][:, 1:] < top
    print(f"[{case}] {label}: degenerate pairs (gap < 1e-6 Ry) below the top "
          f"{int(np.sum((gaps < 1e-6) & below))} of {int(np.sum(below))}", flush=True)

original = pdos_module.atomic_projections


def averaged(eigenvalues):
    """atomic_projections with each degenerate multiplet's weights averaged."""
    e = np.asarray(eigenvalues)[0]

    def wrapper(*args, **kwargs):
        out = np.array(original(*args, **kwargs))
        for k in range(e.shape[0]):
            start = 0
            while start < e.shape[1]:
                end = start + 1
                while end < e.shape[1] and e[k, end] - e[k, end - 1] < 1e-6:
                    end += 1
                out[..., k, :, start:end] = out[..., k, :, start:end].mean(
                    axis=-1, keepdims=True)
                start = end
        return out
    return wrapper


opts = dict(scheme="tetrahedra_opt", emin=emin, emax=top + 0.05, delta_e=0.002,
            spin_axis="z")
a = project_states(cw, pw, ew, ww, **opts)
b = project_states(cf, pf, ef, wf, **opts)
inside = a.energies < top
big = np.abs(b.pdos_by_spin[..., inside]).max()
print(f"[{case}] tetrahedra as they are: {np.abs(a.pdos_by_spin[..., inside] - b.pdos_by_spin[..., inside]).max():.2e} of {big:.3e}", flush=True)
pdos_module.atomic_projections = averaged(ew)
a2 = project_states(cw, pw, ew, ww, **opts)
pdos_module.atomic_projections = averaged(ef)
b2 = project_states(cf, pf, ef, wf, **opts)
pdos_module.atomic_projections = original
print(f"[{case}] multiplets averaged on both sides: {np.abs(a2.pdos_by_spin[..., inside] - b2.pdos_by_spin[..., inside]).max():.2e}", flush=True)
grouped = copy.copy(cf)
grouped.use_symmetry = True  # the group average at every point of the whole grid
c = project_states(grouped, pf, ef, wf, **opts)
print(f"[{case}] wedge against the whole grid with the group average at every point: "
      f"{np.abs(a.pdos_by_spin[..., inside] - c.pdos_by_spin[..., inside]).max():.2e}; "
      f"that against the whole grid {np.abs(c.pdos_by_spin[..., inside] - b.pdos_by_spin[..., inside]).max():.2e}",
      flush=True)
