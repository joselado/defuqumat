"""``norm-atomic`` on a norm-conserving spiral: force and stress against central differences.

The verifier's own cell (``vcells.geometry('htri')``): three hydrogen atoms in a
triclinic box, ``q = b3/3``, ``U = 4`` eV on H-1s, every SCF from scratch at
``conv_thr = 1e-13``. Three steps each, so the ``h^2`` law is a fit and not a
ratio: the residual ``d(h) = FD(h) - analytic`` is fitted to ``a + b h^2`` and
``a`` is what a missing term would leave.

* the force on atom 1, x and z, against ``-(E(x + h) - E(x - h))/2h``;
* the stress along a general symmetric strain direction ``D`` (shear and
  stretch together), ``-(1/V) sum_ij sigma_ij D_ij`` against
  ``(E(t = h) - E(t = -h))/2h / V`` with the cell moved by ``at_cell`` to
  ``(1 + t D) h``, the frozen basis the stress is the derivative in.

The control: the diagonal of the overlap, which ``norm-atomic`` divides by,
held out of the derivative with ``stop_gradient`` (the energy unchanged). The
stress moves by the normalisation's own strain derivative; the force should not
move at all on a norm-conserving dataset, which is the claim being tested.

    PYTHONPATH=<worktree> py1.sh fdnorm.py <kind> <force|stress|control> [h ...]
"""
import os
import sys
import time
from pathlib import Path

import defuqumat

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[2]
print("defuqumat from", defuqumat.__file__, flush=True)
assert defuqumat.__file__.startswith(str(WORKTREE))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import defuqumat.hubbard.projectors as hp  # noqa: E402
from defuqumat.forces import compute_forces  # noqa: E402
from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf import Calculation, run_scf  # noqa: E402
from defuqumat.stress import compute_stress  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

sys.path.insert(0, str(HERE))
import vcells  # noqa: E402

kind, what = sys.argv[1], sys.argv[2]
SCF = dict(conv_thr=1e-13, mixing_beta=0.3, max_iterations=300)
NAME = os.environ.get("VERIFY_GEOMETRY", "htri")
DEGAUSS = float(os.environ.get("VERIFY_DEGAUSS", "0.1"))
D = np.array([[0.3, 0.2, -0.1], [0.2, -0.4, 0.5], [-0.1, 0.5, 1.0]])
t0 = time.time()


def converged(atoms=None, seed=None):
    """``seed``: the reference result, whose density and ``ns`` start this SCF.

    Every displaced SCF starts from the reference state, so it stays on the
    reference's magnetic branch: started from scratch, the magnetic hydrogen
    cell lands on states a few mRy apart at neighbouring geometries and the
    difference reads 1e-3 against an analytic 3.5e-5 (``fdnorm.py`` on
    ``htri3``, ``fd-htri3-norm-atomic-stress.log``).
    """
    text = vcells.spiral("h", NAME, hubbard=True, kind=kind, conv_thr=SCF["conv_thr"], degauss=DEGAUSS,
                         atoms=atoms)
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(vcells.PSEUDO_DIR / s.pseudo_file)
                    for s in system.structure.species)
    calculation = Calculation(system, pseudos)
    start = {} if seed is None else dict(starting_density=seed.density,
                                         starting_ns=seed.ns)
    result = run_scf(system, pseudos, calculation=calculation, **SCF, **start)
    assert result.converged
    return calculation, result


def moment(result):
    return float(np.abs(np.asarray(result.density)[1:3]).max())


def fit(steps, residuals):
    steps = np.asarray(steps)
    a, b = np.linalg.lstsq(np.stack([np.ones_like(steps), steps ** 2], axis=1),
                           np.asarray(residuals), rcond=None)[0]
    return a, b


calculation, result = converged()
rho = np.asarray(result.density)
print(f"[{kind}] E = {result.total_energy:.13f}, iterations {result.iterations}, "
      f"max|m_perp| {np.abs(rho[1:3]).max():.3e}, E_U {result.energy_terms['hubbard']:.6e}, "
      f"t={time.time() - t0:.0f}s", flush=True)
volume = float(calculation.system.cell.volume)

if what == "force":
    steps = [float(h) for h in sys.argv[3:]] or [0.02, 0.01, 0.005]
    force = np.asarray(compute_forces(calculation, result).forces)
    print(f"[{kind}] force\n{force}", flush=True)
    atoms = np.asarray(vcells.geometry(NAME)[1])
    for atom, axis in ((1, 0), (1, 2)):
        residuals = []
        for h in steps:
            energies, moments = [], []
            for sign in (+1, -1):
                moved = atoms.copy()
                moved[atom, axis] += sign * h
                displaced = converged(moved, seed=result)[1]
                energies.append(displaced.total_energy)
                moments.append(moment(displaced))
            print(f"[{kind}]   E(+h) - E0 = {energies[0] - result.total_energy:.3e}, "
                  f"E(-h) - E0 = {energies[1] - result.total_energy:.3e}, m_perp "
                  f"{moments[0]:.4e} {moments[1]:.4e}", flush=True)
            difference = -(energies[0] - energies[1]) / (2 * h)
            residuals.append(difference - force[atom, axis])
            print(f"[{kind}] atom {atom} axis {axis} h={h}: -dE/dx = {difference:.12e}, "
                  f"force {force[atom, axis]:.12e}, FD - force = {residuals[-1]:.3e}, "
                  f"t={time.time() - t0:.0f}s", flush=True)
        a, b = fit(steps, residuals)
        print(f"[{kind}] atom {atom} axis {axis}: residual = {a:.3e} + {b:.3e} h^2", flush=True)

if what == "stress":
    steps = [float(h) for h in sys.argv[3:]] or [0.004, 0.002, 0.001]
    sigma = np.asarray(compute_stress(calculation, result).tensor)
    projected = float(np.sum(sigma * D))
    print(f"[{kind}] stress\n{sigma}\nsum sigma_ij D_ij = {projected:.12e}", flush=True)
    at0 = np.asarray(calculation.system.cell.at)
    pseudos = calculation.pseudos
    residuals = []
    seed = dict(starting_density=result.density, starting_ns=result.ns)
    same = calculation.at_cell(jnp.asarray(at0))
    again = run_scf(same.system, pseudos, calculation=same, **SCF, **seed)
    print(f"[{kind}] seeded SCF at the reference cell through at_cell: E - E0 = "
          f"{again.total_energy - result.total_energy:.3e}", flush=True)
    for h in steps:
        energies, ewalds, moments = [], [], []
        for sign in (+1, -1):
            deformation = np.eye(3) + sign * h * D
            moved = calculation.at_cell(jnp.asarray(at0 @ deformation.T))
            strained = calculation.at_strain(jnp.asarray(sign * h * D))
            ewalds.append((float(moved.ewald), float(strained.ewald)))
            displaced = run_scf(moved.system, pseudos, calculation=moved, **SCF, **seed)
            assert displaced.converged
            energies.append(displaced.total_energy)
            moments.append(moment(displaced))
        print(f"[{kind}]   E(+h) - E0 = {energies[0] - result.total_energy:.3e}, "
              f"E(-h) - E0 = {energies[1] - result.total_energy:.3e}, m_perp "
              f"{moments[0]:.4e} {moments[1]:.4e}", flush=True)
        difference = -(energies[0] - energies[1]) / (2 * h) / volume
        residuals.append(difference - projected)
        print(f"[{kind}] h={h}: -(1/V) dE/dt = {difference:.12e}, sum sigma D = "
              f"{projected:.12e}, FD - stress = {residuals[-1]:.3e}; Ewald at_cell - "
              f"at_strain at +h {ewalds[0][0] - ewalds[0][1]:.2e}, at -h "
              f"{ewalds[1][0] - ewalds[1][1]:.2e}, t={time.time() - t0:.0f}s", flush=True)
    a, b = fit(steps, residuals)
    print(f"[{kind}] stress residual = {a:.3e} + {b:.3e} h^2", flush=True)

if what == "control":
    force = np.asarray(compute_forces(calculation, result).forces)
    sigma = np.asarray(compute_stress(calculation, result).tensor)
    jax.clear_caches()
    original = hp.lowdin_transform

    def frozen_diagonal(overlap, normalize_only=False):
        if normalize_only:
            overlap = jnp.diag(jax.lax.stop_gradient(jnp.diag(overlap)))
            return hp._inverse_sqrt(overlap).T
        return original(overlap, normalize_only)

    hp.lowdin_transform = frozen_diagonal
    try:
        fresh = Calculation(calculation.system, calculation.pseudos)
        force_c = np.asarray(compute_forces(fresh, result).forces)
        sigma_c = np.asarray(compute_stress(fresh, result).tensor)
    finally:
        hp.lowdin_transform = original
    print(f"[{kind}] control (normalisation frozen): force moved by "
          f"{np.abs(force_c - force).max():.3e} on {np.abs(force).max():.3e}; stress moved by "
          f"{np.abs(sigma_c - sigma).max():.3e} on {np.abs(sigma).max():.3e}, "
          f"sum (sigma_c - sigma) D = {float(np.sum((sigma_c - sigma) * D)):.3e}", flush=True)
print(f"[{kind}] done t={time.time() - t0:.0f}s", flush=True)
