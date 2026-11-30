"""P207 probe 2: the converged term after an SCF, and the sibling (bands, NSCF, DOS, PDOS).

Usage: probe_scf.py <worktree> <cell> <conv_thr> [efield]     cell in {h2c, h2c-nc, h4}

One SCF through the Calculator. ``BerryFieldSetup.term`` is wrapped to keep the last
term the loop built (the one the final diagonalisation ran under, ``nberrycyc``-th
of the last iteration). Then, at the SCF's density (``fixed_density_hamiltonians``):

  S1  the dense eigenvalues of H + T', T' = term(result.wavefunctions), against
      result.eigenvalues; the same with T_last (the loop's own) and with no term (the arm);
  S2  |T' - T_last| as matrices, and the residual |(H + T') psi - e psi| of the SCF states;
  S3  the sibling: get_nscf(), get_dos() (its dos_states), get_pdos() (its pdos_states),
      get_bands(kpoints = the SCF's own list), each against result.eigenvalues and against
      the dense eigenvalues of H alone.
With ``efield = 0`` the same lines are the control: there the term is zero.
"""
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
import common  # noqa: E402

root = common.setup(sys.argv[1])
cell = sys.argv[2]
conv_thr = float(sys.argv[3])
efield = sys.argv[4] if len(sys.argv) > 4 else None

import jax.numpy as jnp  # noqa: E402

import defuqumat.scf.berryfield as bf  # noqa: E402
from defuqumat import Calculator  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402

CELLS = {
    "h2c": ("h2-dimer-chain-lelfield.in", [], "efield = 0.01"),
    "h2c-nc": ("h2-dimer-chain-lelfield.in",
               [("nosym = .true.", "nosym = .true.\n    noncolin = .true., "
                 "starting_magnetization(1) = 0.5, angle1(1) = 90.0")], "efield = 0.01"),
    "h4": ("h-chain-90deg-lelfield.in",
           [("ecutwfc = 25.0", "ecutwfc = 8.0"),
            (", startingwfc = 'file', startingpot = 'file'", "")], "efield = 0.001"),
}
name, swaps, field_text = CELLS[cell]
if efield is not None:
    swaps = swaps + [(field_text, f"efield = {efield}")]
text = common.text_of(root, name, swaps)

recorded = []
original_term = bf.BerryFieldSetup.term


def recording_term(self, wavefunctions, spin=0, calculation=None):
    out = original_term(self, wavefunctions, spin, calculation)
    recorded.append(out)
    return out


bf.BerryFieldSetup.term = recording_term
calc = Calculator.from_text(text, pseudo_dir=str(root / "tests" / "data" / "pseudo"),
                            conv_thr=conv_thr)
result = calc.get_scf()
bf.BerryFieldSetup.term = original_term
calculation = calc.calculation
field = calculation.berry_field
system = calculation.system
nk = system.kpoints.nk
print(common.stamp(), cell, "conv_thr", conv_thr, "efield", field.efield, "active", field.active,
      "converged", result.converged, "iterations", getattr(result, "iterations", None),
      "terms built", len(recorded), flush=True)
e_scf = np.asarray(result.eigenvalues).reshape(nk, -1)
nbnd = e_scf.shape[1]
nocc = field.occupied()
print(common.stamp(), "SCF levels k=0:", np.round(e_scf[0], 7).tolist(), "gap",
      round(float(e_scf[:, nocc].min() - e_scf[:, nocc - 1].max()), 5), flush=True)

(h,) = fixed_density_hamiltonians(calculation, result.density)
wf = jnp.asarray(result.wavefunctions)
arms = {"none": h}
if field.active:
    t_prime = field.term(wf, 0, calculation)
    arms["T' (final states)"] = common.attach(h, t_prime)
    t_last = recorded[-1]
    arms["T_last (the loop's)"] = common.attach(h, t_last)
    worst = max(float(np.abs(np.asarray(t_prime.matrix(ik)) - np.asarray(t_last.matrix(ik))).max())
                for ik in range(nk))
    scale = max(float(np.abs(np.asarray(t_prime.matrix(ik))).max()) for ik in range(nk))
    print(common.stamp(), f"S2 |T' - T_last| {worst:.3e} of max |T'| {scale:.4g}", flush=True)
dense = {}
for label, ham in arms.items():
    blocks = common.dense_blocks(ham, nk)
    levels = np.array([np.linalg.eigvalsh(m)[:nbnd] for m, _, _ in blocks])
    dense[label] = levels
    gap_occ = np.abs(levels[:, :nocc] - e_scf[:, :nocc]).max()
    gap_all = np.abs(levels - e_scf).max()
    print(common.stamp(), f"S1 dense H + [{label}] vs SCF eigenvalues: occupied {gap_occ:.3e}, "
          f"all {nbnd} bands {gap_all:.3e} Ry", flush=True)
    # residual of the SCF's own states under this operator
    res = 0.0
    for ik in range(nk):
        m, _, live = blocks[ik]
        psi = np.asarray(wf[0, ik])[:, live].T[:, :nocc]
        r = m @ psi - psi * e_scf[ik, :nocc][None, :]
        res = max(res, float(np.linalg.norm(r, axis=0).max()))
    print(common.stamp(), f"S2 residual of the SCF occupied states under H + [{label}]: "
          f"{res:.3e}", flush=True)


def levels_of(obj):
    return np.asarray(obj.eigenvalues).reshape(nk, -1)[:, :nbnd]


def compare(label, levels):
    n = min(levels.shape[1], nbnd)
    line = f"S3 {label}: vs SCF {np.abs(levels[:, :n] - e_scf[:, :n]).max():.3e}"
    line += f", vs dense H alone {np.abs(levels[:, :n] - dense['none'][:, :n]).max():.3e} Ry"
    print(common.stamp(), line, flush=True)


try:
    compare("get_nscf()", levels_of(calc.get_nscf()))
except Exception as error:  # noqa: BLE001
    print(common.stamp(), "S3 get_nscf raised", type(error).__name__, str(error)[:200])
try:
    calc.get_dos()
    compare("get_dos() dos_states", levels_of(calc.dos_states))
except Exception as error:  # noqa: BLE001
    print(common.stamp(), "S3 get_dos raised", type(error).__name__, str(error)[:200])
try:
    calc.get_pdos()
    states = calc.pdos_states
    compare("get_pdos() pdos_states", np.asarray(getattr(states, "eigenvalues", states[0]
                                                         if isinstance(states, tuple) else
                                                         states)).reshape(nk, -1)[:, :nbnd])
except Exception as error:  # noqa: BLE001
    print(common.stamp(), "S3 get_pdos raised", type(error).__name__, str(error)[:200])
try:
    compare("get_bands(the SCF's own list)", levels_of(calc.get_bands(system.kpoints)))
except Exception as error:  # noqa: BLE001
    print(common.stamp(), "S3 get_bands raised", type(error).__name__, str(error)[:200])
print(common.stamp(), "done", flush=True)
