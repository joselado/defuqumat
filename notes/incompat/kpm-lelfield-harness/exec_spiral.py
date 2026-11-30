"""P207 executor harness, S5 (D5's condition): the spiral with lelfield at its SCF, end to end.

Usage: exec_spiral.py <worktree> <conv_thr> [N ...]

``tests/data/qe/h-chain-spiral-lelfield.in`` at 8 Ry (the spiral of I85, q = b3/4, the field
across the chain on strings of 3), its SCF through the Calculator, at the lifted commit with
no patch. ``get_kpm_pdos(spin_axis="z")`` and ``get_kpm_pdos()`` (the default, ``"local"``,
the axes from the SCF's own states through ``local_axes``, the same result that gives the
term) against ``get_pdos``'s computation on the SCF's states: the charge of each curve below
mid-gap against ``sum_k w_k sum_{e_n < mid} W_+-``, ``W_+-`` P203's weights
(``atomic_projections(components="spin")``, ``resolve_spin_axis`` at the same axes). The arm
(no H_E) is the same call with ``with_berry_terms`` replaced by the identity, labelled.
Also V10 and V12's matrix row at this SCF (the spiral's dense ``SpinorHamiltonian.matrix``).
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

root = common.setup(sys.argv[1])
conv_thr = float(sys.argv[2])
counts = [int(x) for x in sys.argv[3:]] or [1024, 2048]

import defuqumat.kpm.dos as kdos  # noqa: E402
from defuqumat import Calculator  # noqa: E402
from defuqumat.kpm.moments import live_mask  # noqa: E402
from defuqumat.projwfc.projections import atomic_projections, calculation_channels  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402
from defuqumat.workflows.pdos import laboratory_to_turned, resolve_spin_axis  # noqa: E402

import os  # noqa: E402

# EFIELD=0.0 in the environment runs the same chain with no field: the control of the floor
EFIELD = os.environ.get("EFIELD", "0.001")
text = common.text_of(root, "h-chain-spiral-lelfield.in", (("ecutwfc = 25.0", "ecutwfc = 8.0"),
                                                         ("efield = 0.001", f"efield = {EFIELD}")))
calculator = Calculator.from_text(text, pseudo_dir=str(root / "tests" / "data" / "pseudo"),
                                  conv_thr=conv_thr)
t0 = time.time()
result = calculator.get_scf()
calc = calculator.calculation
system = calc.system
e = np.asarray(result.eigenvalues)
nocc = calc.berry_field.occupied()
mid = 0.5 * (e[:, nocc - 1].max() + e[:, nocc].min())
m = np.asarray(result.density)
dv = float(system.cell.volume) / m[0].size
print(common.stamp(), f"spiral (efield {EFIELD}) SCF at conv_thr {conv_thr:g}: {time.time() - t0:.1f} s, converged "
      f"{result.converged}, nk {system.kpoints.nk}, nocc {nocc}, gap "
      f"{e[:, nocc].min() - e[:, nocc - 1].max():.4f} Ry, mid {mid:.5f}; absolute moment "
      f"{float(np.linalg.norm(m[1:], axis=0).sum() * dv):.4f} bohr magnetons", flush=True)

(h,) = fixed_density_hamiltonians(calc, result.density)
(hb,) = kdos.with_berry_terms(calc, (h,), result)
if hb.berry is None:  # no field: V12's term is zero
    import types
    hb = types.SimpleNamespace(berry=types.SimpleNamespace(matrix=lambda ik: np.zeros((h.ndim, h.ndim))))
states = np.asarray(result.wavefunctions)
mask = np.asarray(live_mask(h))
v10 = v10_0 = v12 = scale = 0.0
for ik in range(system.kpoints.nk):
    live = mask[ik]
    mat = np.asarray(h.matrix(ik))[np.ix_(live, live)]
    t = np.asarray(hb.berry.matrix(ik))[np.ix_(live, live)]
    psi = states[0, ik, :nocc][:, live].T
    p = psi @ psi.conj().T
    q = np.eye(p.shape[0]) - p
    nb = e.shape[1]
    v10 = max(v10, float(np.abs(np.linalg.eigvalsh(mat + t)[:nb] - e[ik]).max()))
    v10_0 = max(v10_0, float(np.abs(np.linalg.eigvalsh(mat)[:nb] - e[ik]).max()))
    v12 = max(v12, float(np.abs(t + q @ mat @ p + p @ mat @ q).max()))
    scale = max(scale, float(np.abs(t).max()))
print(common.stamp(), f"V10 {v10:.3e} Ry (no term {v10_0:.3e}); V12 {v12:.3e} of max |T'| "
      f"{scale:.3e}", flush=True)

labels = [c for c in calculation_channels(calc) if c.s_z > 0]
below = (e < mid).astype(float)
k_weights = np.asarray(system.kpoints.weights)
components = atomic_projections(calc, result.wavefunctions, components="spin")


def reference(spin_axis, axes=None):
    weights, _, _ = resolve_spin_axis(
        components, labels, None, system.structure.nat, spin_axis, spiral=True,
        axes=None if axes is None else laboratory_to_turned(axes, calc))
    return np.einsum("k,skpb,kb->sp", k_weights, np.asarray(weights), below)


original = kdos.with_berry_terms
for n in counts:
    for label, options in (("z", dict(spin_axis="z")), ("local (default)", {})):
        t0 = time.time()
        kpm = calculator.get_kpm_pdos(n_moments=n, **options)
        took = time.time() - t0
        ref = reference("z") if label == "z" else reference("local", kpm.spin_axes)
        kdos.with_berry_terms = lambda c, hs, r: hs  # the arm only
        bare = calculator.get_kpm_pdos(n_moments=n, **options)
        kdos.with_berry_terms = original
        q, q0 = np.asarray(kpm.charges_at(mid)), np.asarray(bare.charges_at(mid))
        if label == "z":
            # (1, 2 nproj) with up and down columns, against the reference's (2, nproj) rows:
            # put the columns on rows by their s_z (the first version broadcast (1, 2) against
            # (2, 1) and read the up/down split, the Fable read of P207)
            up = [i for i, c in enumerate(kpm.channels) if c.s_z > 0]
            down = [i for i, c in enumerate(kpm.channels) if c.s_z < 0]
            q, q0 = (np.stack([x[0, up], x[0, down]]) for x in (q, q0))
        assert q.shape == ref.shape, (q.shape, ref.shape)
        axes = "" if kpm.spin_axes is None else f", axes {np.round(kpm.spin_axes, 4).tolist()}"
        print(common.stamp(), f"S5 N = {n}, spin_axis {label} ({took:.1f} s){axes}: charges "
              f"{np.round(q, 6).tolist()}, |KPM - P203 weights| {np.abs(q - ref).max():.3e}; "
              f"arm no H_E {np.abs(q0 - ref).max():.3e}; rows exchanged "
              f"{np.abs(q - ref[::-1]).max():.3e}", flush=True)
print(common.stamp(), "done", flush=True)
