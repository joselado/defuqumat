"""``at_cell`` on a spiral against a fresh spiral ``Calculation`` at the new cell.

An isotropic scaling of the cell by ``s`` with both cutoffs divided by ``s^2``
keeps every sphere -- the two wavefunction spheres, the resident one and the
laboratory one -- on the same Miller indices, so the moved calculation and a
fresh one built at the new cell are the same calculation, and every number is
an identity: the frozen energy at one state, the force and the stress, and the
SCF from scratch. The moved calculation is taken as a variable-cell step takes
it, ``at_cell`` then ``at_positions``, which rebuilds ``wfcU`` from
``basis_kpoints``.

    PYTHONPATH=<worktree> py1.sh atcell.py <us|paw|nc> <none|atomic|ortho-atomic> [scale]

``SPIRAL_ATCELL_CONTROL=1`` puts the unshifted list back on ``basis_kpoints``,
which is what ``at_cell`` did before.
"""
import os
import re
import sys
from pathlib import Path

import defuqumat

print("defuqumat from", defuqumat.__file__, flush=True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from defuqumat.forces import compute_forces  # noqa: E402
from defuqumat.forces.energy import FrozenState, energy_at, state_from_result  # noqa: E402
from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf import Calculation, run_scf  # noqa: E402
from defuqumat.stress import compute_stress  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells  # noqa: E402

dataset, kind = sys.argv[1], sys.argv[2]
scale = float(sys.argv[3]) if len(sys.argv) > 3 else 1.02
hubbard = kind != "none"
tag = f"{dataset}-{kind}"
control = os.environ.get("SPIRAL_ATCELL_CONTROL") == "1"


def text_at(s):
    atoms = tuple(tuple(s * x for x in a) for a in cells.ATOMS)
    text = cells.spiral(dataset, hubbard=hubbard, kind=kind if hubbard else "atomic",
                        atoms=atoms)
    _, _, _, rho_cut, _ = cells.ELEMENT[dataset]
    text = re.sub(r"celldm\(1\) = [0-9.]+", f"celldm(1) = {cells.A * s!r}", text)
    text = re.sub(r"ecutwfc = [0-9.]+", f"ecutwfc = {25.0 / s ** 2!r}", text)
    text = re.sub(r"ecutrho = [0-9.]+", f"ecutrho = {rho_cut / s ** 2!r}", text)
    return text


def build(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(cells.PSEUDO_DIR / sp.pseudo_file)
                    for sp in system.structure.species)
    return system, pseudos, Calculation(system, pseudos)


system0, pseudos, calc0 = build(text_at(1.0))
system1, _, fresh = build(text_at(scale))
assert fresh.basis.dense.grid == calc0.basis.dense.grid
assert fresh.basis.smooth.grid == calc0.basis.smooth.grid
# The same G-vectors in every sphere; their order may differ where two have the
# same modulus to round-off, so the states are carried over by box index.
mask0 = np.asarray(calc0.basis.planewaves.mask)
mask1 = np.asarray(fresh.basis.planewaves.mask)
index0, index1 = np.asarray(calc0.fft_index), np.asarray(fresh.fft_index)
assert mask0.shape == mask1.shape
PERMUTATION = []
for row in range(mask0.shape[0]):
    assert np.array_equal(np.sort(index0[row][mask0[row]]), np.sort(index1[row][mask1[row]]))
    where = {int(g): p for p, g in enumerate(index0[row]) if mask0[row][p]}
    PERMUTATION.append([(p, where[int(g)]) for p, g in enumerate(index1[row]) if mask1[row][p]])
if calc0.spiral_dense is not None:
    assert np.array_equal(np.sort(np.asarray(fresh.spiral_dense.fft_index)),
                          np.sort(np.asarray(calc0.spiral_dense.fft_index)))
print(f"[{tag}] same spheres at scale {scale}", flush=True)


def reordered(psi):
    """A state of ``fresh`` in the plane-wave order of ``calc0`` (up: row k, down: row nk + k)."""
    psi = np.asarray(psi)
    nk, npwx = psi.shape[1], mask0.shape[1]
    out = np.zeros_like(psi)
    for k in range(nk):
        for component, row in ((0, k), (1, nk + k)):
            source, target = np.array(PERMUTATION[row]).T
            out[:, k, :, component * npwx + target] = psi[:, k, :, component * npwx + source]
    return jnp.asarray(out)

moved = calc0.at_cell(jnp.asarray(system1.cell.at))
if control:
    moved.basis_kpoints = moved.system.kpoints
moved = moved.at_positions(jnp.asarray(system1.structure.positions))
print(f"[{tag}] Ewald alpha: moved {moved.ewald_sum.alpha}, fresh {fresh.ewald_sum.alpha}; "
      f"translations {moved.ewald_sum.translations.shape[0]} and "
      f"{fresh.ewald_sum.translations.shape[0]}", flush=True)
print(f"[{tag}] positions moved - fresh = "
      f"{np.abs(np.asarray(moved.system.structure.positions) - np.asarray(system1.structure.positions)).max():.3e}",
      flush=True)

result = run_scf(system1, pseudos, calculation=fresh, conv_thr=1e-10, mixing_beta=0.3,
                 max_iterations=300)
print(f"[{tag}] fresh SCF converged={result.converged} E={result.total_energy:.12f}",
      flush=True)
state = state_from_result(result)
mine = FrozenState(wavefunctions=reordered(state.wavefunctions), weights=state.weights,
                   eigenvalues=state.eigenvalues, entropy=state.entropy)
e_fresh = float(energy_at(fresh, state, spinors=True))
e_moved = float(energy_at(moved, mine, spinors=True))
print(f"[{tag}] frozen energy: moved - fresh = {e_moved - e_fresh:.3e} Ry "
      f"(fresh - SCF {e_fresh - result.total_energy:.3e})", flush=True)
terms_fresh = energy_at(fresh, state, spinors=True, terms=True)
terms_moved = energy_at(moved, mine, spinors=True, terms=True)
for name in terms_fresh:
    delta = float(terms_moved[name]) - float(terms_fresh[name])
    if abs(delta) > 1e-13:
        print(f"[{tag}]   term {name}: moved - fresh = {delta:.3e} Ry", flush=True)
if os.environ.get("SPIRAL_ATCELL_TERMS_ONLY") == "1":
    raise SystemExit(0)
f_fresh = np.asarray(compute_forces(fresh, state).forces)
f_moved = np.asarray(compute_forces(moved, mine).forces)
print(f"[{tag}] force: moved - fresh = {np.abs(f_moved - f_fresh).max():.3e} on "
      f"{np.abs(f_fresh).max():.3e}", flush=True)
s_fresh = np.asarray(compute_stress(fresh, state).tensor)
s_moved = np.asarray(compute_stress(moved, mine).tensor)
print(f"[{tag}] stress: moved - fresh = {np.abs(s_moved - s_fresh).max():.3e} on "
      f"{np.abs(s_fresh).max():.3e}", flush=True)
# The Ewald sum is the one term that differs: QE's alpha is chosen from
# ``ecutrho`` in Ry, which the fresh calculation scales, so the two truncate
# the sum differently (both inside ewald_alpha's 1e-7 bound). With the fresh
# calculation's sum on the moved one, everything else is an identity.
moved.ewald_sum, moved.ewald = fresh.ewald_sum, fresh.ewald
moved.__dict__.pop("_energy_gradient", None)
moved.__dict__.pop("_strain_gradient", None)
print(f"[{tag}] one Ewald sum: energy {float(energy_at(moved, mine, spinors=True)) - e_fresh:.3e}, "
      f"force {np.abs(np.asarray(compute_forces(moved, mine).forces) - f_fresh).max():.3e}, "
      f"stress {np.abs(np.asarray(compute_stress(moved, mine).tensor) - s_fresh).max():.3e}",
      flush=True)
# What only the SCF reads: the Hamiltonian of each, diagonalised at the fresh
# run's (rho, becsum, ns). The levels do not depend on the plane-wave order.
from defuqumat.workflows.nscf import fixed_density_states  # noqa: E402

extra = {}
if fresh.is_paw:
    extra["becsum"] = result.becsum
if hubbard:
    extra["ns"] = result.ns
_, _, levels_fresh, _ = fixed_density_states(system1, pseudos, result.density,
                                             conv_thr=1e-11, calculation=fresh, **extra)
_, _, levels_moved, _ = fixed_density_states(moved.system, pseudos, result.density,
                                             conv_thr=1e-11, calculation=moved, **extra)
print(f"[{tag}] fixed-density levels: moved - fresh = "
      f"{np.abs(np.sort(np.asarray(levels_moved), axis=-1) - np.sort(np.asarray(levels_fresh), axis=-1)).max():.3e} Ry",
      flush=True)
again = run_scf(moved.system, pseudos, calculation=moved, conv_thr=1e-10, mixing_beta=0.3,
                max_iterations=300)
print(f"[{tag}] SCF from scratch on the moved calculation: converged={again.converged} "
      f"E - fresh E = {again.total_energy - result.total_energy:.3e} Ry", flush=True)
