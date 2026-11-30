"""Review probe B (P207, second read): the spin spiral with lelfield at its SCF, which side owns each gap.

Usage: probe_b.py <worktree> <conv_thr> <efield>

``h-chain-spiral-lelfield.in`` at 8 Ry (the cell of the S5 harness). No KPM entry point is
called under an active field (the spiral's refusal may be back in the tree), so every row
is dense: ``H`` the fixed-density matrix at the SCF's density, ``T'`` from
``with_berry_terms``.

1. V10 split by band: |eig(H + T') - e_SCF| and |eig(H) - e_SCF| per band, max over k.
2. The occupied state: 1 - |<v_dense|u_SCF>|^2 for H + T' and for H.
3. V12 with its control arm: T' and the hand-built term (each component on its own rows,
   and both on the up rows, I85) against -(Q H P + P H Q).
4. The charges below mid-gap along z and along x: P203's weights of the SCF's states (the
   S5 reference), the same weights of the dense states of H + T', and of H.
5. At efield = 0 only: the facade's get_kpm_pdos(spin_axis="z") against the same
   reference, P206's baseline.
"""
import sys
import time
import types
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1]).resolve()
conv_thr, efield = float(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(root))
sys.path.insert(0, str(HERE))
import defuqumat  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
assert str(root) in defuqumat.__file__

import jax.numpy as jnp  # noqa: E402

import fast_head as fast  # noqa: E402

fast.ROOT = root / "tests"
fast.PSEUDO = fast.ROOT / "data" / "pseudo"
fast.QE = fast.ROOT / "data" / "qe"

from defuqumat import Calculator  # noqa: E402
from defuqumat.kpm.dos import with_berry_terms  # noqa: E402
from defuqumat.projwfc.projections import atomic_projections, calculation_channels  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402
from defuqumat.workflows.pdos import laboratory_to_turned, resolve_spin_axis  # noqa: E402

T0 = time.time()


def stamp():
    return f"[t={time.time() - T0:.0f}s]"


text = (fast.QE / "h-chain-spiral-lelfield.in").read_text()
for old, new in (("ecutwfc = 25.0", "ecutwfc = 8.0"), ("efield = 0.001", f"efield = {efield}")):
    assert old in text, old
    text = text.replace(old, new)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    calculator = Calculator.from_text(text, pseudo_dir=str(fast.PSEUDO), conv_thr=conv_thr,
                                      announce=False)
    result = calculator.get_scf()
calc = calculator.calculation
system = calc.system
nk = system.kpoints.nk
active = bool(calc.berry_field.active)
e = np.asarray(result.eigenvalues)
nocc = calc.berry_field.occupied()
mid = 0.5 * (e[:, nocc - 1].max() + e[:, nocc].min())
tail = ", ".join(f"{float(entry['accuracy']):.2e}" for entry in result.history[-3:])
print(stamp(), f"spiral SCF conv_thr {conv_thr:g}, efield {efield}: field active {active}, "
      f"{result.iterations} iterations, accuracy [{tail}], nk {nk}, nocc {nocc}, nbnd "
      f"{e.shape[1]}, gap {e[:, nocc].min() - e[:, nocc - 1].max():.4f} Ry", flush=True)

(h,) = fixed_density_hamiltonians(calc, result.density)
(hb,) = with_berry_terms(calc, (h,), result)
states = np.asarray(result.wavefunctions)
nb = e.shape[1]
d_with = np.zeros((nk, nb))
d_without = np.zeros((nk, nb))
deficit = {"H + T'": 0.0, "H": 0.0}
v12 = {"T' (attached)": 0.0}
scale = 0.0
hand = hand_up = None
if active:
    stand_in = types.SimpleNamespace(wavefunctions=result.wavefunctions)
    hand = fast._hand_terms(calc, stand_in)
    hand_up = fast._hand_terms(calc, stand_in, up_rows_only=True)
    v12.update({"hand, own rows": 0.0, "hand, both on the up rows (I85)": 0.0,
                "T' against hand, own rows": 0.0})
dense = {"H + T'": np.zeros((1, nk, nb, h.ndim), complex),
         "H": np.zeros((1, nk, nb, h.ndim), complex)}
dense_e = {"H + T'": np.zeros((nk, nb)), "H": np.zeros((nk, nb))}
for ik in range(nk):
    live = fast._live(calc, ik)
    m = np.asarray(h.matrix(ik))[np.ix_(live, live)]
    t = (np.asarray(hb.berry.matrix(ik))[np.ix_(live, live)] if active
         else np.zeros_like(m))
    psi = states[0, ik, :nocc][:, live].T
    p = psi @ psi.conj().T
    q = np.eye(p.shape[0]) - p
    coupling = q @ m @ p + p @ m @ q
    scale = max(scale, float(np.abs(t).max()))
    v12["T' (attached)"] = max(v12["T' (attached)"], float(np.abs(t + coupling).max()))
    if active:
        own = hand[ik][np.ix_(live, live)]
        up = hand_up[ik][np.ix_(live, live)]
        v12["hand, own rows"] = max(v12["hand, own rows"], float(np.abs(own + coupling).max()))
        v12["hand, both on the up rows (I85)"] = max(
            v12["hand, both on the up rows (I85)"], float(np.abs(up + coupling).max()))
        v12["T' against hand, own rows"] = max(v12["T' against hand, own rows"],
                                               float(np.abs(t - own).max()))
    for name, matrix, target in (("H + T'", m + t, d_with), ("H", m, d_without)):
        ee, vv = np.linalg.eigh(matrix)
        target[ik] = np.abs(ee[:nb] - e[ik])
        dense_e[name][ik] = ee[:nb]
        dense[name][0, ik][:, live] = vv[:, :nb].T
        overlap = np.abs(vv[:, :nocc].conj().T @ psi) ** 2
        deficit[name] = max(deficit[name], float(1.0 - overlap.sum() / nocc))
print(stamp(), "1. V10 by band, max over k, |eig - e_SCF| in Ry: with T' "
      + ", ".join(f"{x:.3e}" for x in d_with.max(axis=0)) + "; without "
      + ", ".join(f"{x:.3e}" for x in d_without.max(axis=0))
      + f" (bands 1 to {nocc} occupied)", flush=True)
print(stamp(), "2. occupied state, 1 - |<dense|SCF>|^2, max over k: "
      + ", ".join(f"{k} {v:.3e}" for k, v in deficit.items()), flush=True)
print(stamp(), f"3. V12 against -(QHP + PHQ), max |T'| {scale:.3e}: "
      + "; ".join(f"{k} {v:.3e}" for k, v in v12.items()), flush=True)

labels = [c for c in calculation_channels(calc) if c.s_z > 0]
k_weights = np.asarray(system.kpoints.weights)
nat = system.structure.nat


def charges(store, energies, spin_axis, axes=None):
    components = atomic_projections(calc, jnp.asarray(store), components="spin")
    weights, _, _ = resolve_spin_axis(
        components, labels, None, nat, spin_axis, spiral=True,
        axes=None if axes is None else laboratory_to_turned(axes, calc))
    below = (energies < mid).astype(float)
    return np.einsum("k,skpb,kb->sp", k_weights, np.asarray(weights), below)


x_axis = np.array([[1.0, 0.0, 0.0]])
for label, options in (("z", dict(spin_axis="z")), ("x", dict(spin_axis="local", axes=x_axis))):
    ref = charges(result.wavefunctions, e, **options)
    rows = {name: charges(dense[name], dense_e[name], **options) for name in dense}
    print(stamp(), f"4. charges below mid-gap along {label}: SCF states (S5's reference) "
          f"{np.round(ref.ravel(), 7).tolist()} total {ref.sum():.7f}; "
          + "; ".join(f"dense {name} {np.round(q.ravel(), 7).tolist()} total {q.sum():.7f}, "
                      f"|minus reference| {np.abs(q - ref).max():.3e}"
                      for name, q in rows.items()), flush=True)

if not active:
    ref = charges(result.wavefunctions, e, "z")
    for n in (1024, 4096):
        kpm = calculator.get_kpm_pdos(n_moments=n, spin_axis="z")
        q = np.asarray(kpm.charges_at(mid))
        print(stamp(), f"5. efield = 0, facade get_kpm_pdos(spin_axis='z', N = {n}): charges "
              f"{np.round(q.ravel(), 7).tolist()}, shapes {q.shape} and {ref.shape}; curve by "
              f"curve |KPM - reference| {np.abs(q.ravel() - ref.ravel()).max():.3e}; broadcast "
              f"as the S5 harness took it {np.abs(q - ref).max():.3e}", flush=True)
print(stamp(), "done", flush=True)
