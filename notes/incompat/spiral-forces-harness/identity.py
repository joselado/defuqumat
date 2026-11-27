"""The force and the stress of an augmented (and/or DFT+U) spiral against its supercell.

One density: the spiral's SCF ``(rho, becsum, ns)`` is handed to a fixed-density
solve of the spiral itself and, unfolded and turned onto every cell, of the
four-cell supercell, so both sides diagonalise the same Hamiltonian and the
comparison is of the derivative, not of two SCF convergences (I20's method).

    PYTHONPATH=<worktree> py1.sh identity.py <us|paw|nc> <none|atomic|ortho-atomic> <stages>

``stages`` is a comma list of: ``energy`` (frozen functional against the SCF
total), ``force``, ``stress``, ``ctl-aug`` (cross table frozen under the move),
``ctl-wfcu`` (``wfcU`` frozen under the move), ``ctl-eu`` (E_U dropped).
"""
import os
import sys
import time
from pathlib import Path

import defuqumat

print("defuqumat from", defuqumat.__file__, flush=True)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import defuqumat.forces.energy as fe  # noqa: E402
import defuqumat.stress.energy as se  # noqa: E402
from defuqumat.forces import compute_forces  # noqa: E402
from defuqumat.forces.energy import FrozenState, energy_at, state_from_result  # noqa: E402
from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf import Calculation, run_scf  # noqa: E402
from defuqumat.scf.driver import Calculation as DriverCalculation  # noqa: E402
from defuqumat.stress import compute_stress  # noqa: E402
from defuqumat.system import build_system  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_states  # noqa: E402
from defuqumat.workflows.spiral import unfold_spiral_density  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cells  # noqa: E402

dataset, kind, stages = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
OUT = Path(os.environ.get("SPIRAL_FORCES_OUT", "/tmp"))
OUT.mkdir(parents=True, exist_ok=True)
hubbard = kind != "none"
Q = 0.25
CELLS = 4
NAT = len(cells.ATOMS)
SCF = dict(conv_thr=1e-10, mixing_beta=float(os.environ.get("SPIRAL_FORCES_BETA", "0.3")),
           max_iterations=int(os.environ.get("SPIRAL_FORCES_MAXITER", "300")))
SOLVE = 1.0e-10
tag = f"{dataset}-{kind}"

if os.environ.get("SPIRAL_FORCES_GUARDS", "patch") == "patch":
    # Measurement before the guard is lifted in the tree.
    fe.reject_spinor_spiral = lambda calculation: None
    se.reject_spinor_spiral = lambda calculation: None
    import defuqumat.forces.chunked as fc
    fc.reject_spinor_spiral = lambda calculation: None


def build(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(cells.PSEUDO_DIR / s.pseudo_file)
                    for s in system.structure.species)
    return system, pseudos


def frozen(calculation, eigenvalues, states):
    eigenvalues = jnp.asarray(eigenvalues)
    weights, levels = calculation.occupations(eigenvalues)
    return FrozenState(wavefunctions=jnp.asarray(states), weights=jnp.asarray(weights),
                       eigenvalues=eigenvalues,
                       entropy=float(levels.get("smearing", 0.0)))


def turn_pair(x, y, j, sense):
    """(mx, my) of the home cell turned by ``sense * 2 pi q j`` about z."""
    angle = sense * 2.0 * np.pi * Q * j
    c, s = np.cos(angle), np.sin(angle)
    return c * x - s * y, s * x + c * y


def turned_becsum(becsum_, sense=-1):
    """Each species' ``(4, NAT, nh, nh)`` onto ``(4, CELLS NAT, nh, nh)``, cell-major."""
    out = []
    for block in becsum_:
        if block is None:
            out.append(None)
            continue
        block = np.asarray(block)
        big = np.empty((4, CELLS * NAT) + block.shape[2:], dtype=block.dtype)
        for j in range(CELLS):
            for a in range(NAT):
                big[0, NAT * j + a] = block[0, a]
                big[3, NAT * j + a] = block[3, a]
                big[1, NAT * j + a], big[2, NAT * j + a] = turn_pair(
                    block[1, a], block[2, a], j, sense)
        out.append(jnp.asarray(big))
    return tuple(out)


def turned_ns(ns, sense=-1):
    """``(4, NAT, l, l)`` blocks ``(uu, ud, du, dd)`` onto ``(4, CELLS NAT, l, l)``."""
    ns = np.asarray(ns)
    out = np.empty((4, CELLS * NAT) + ns.shape[2:], dtype=complex)
    for j in range(CELLS):
        phase = np.exp(sense * 2j * np.pi * Q * j)
        for a in range(NAT):
            out[0, NAT * j + a], out[3, NAT * j + a] = ns[0, a], ns[3, a]
            out[1, NAT * j + a] = phase * ns[1, a]
            out[2, NAT * j + a] = np.conj(phase) * ns[2, a]
    return out


def report(name, spiral, supercell, scale_floor=1e-3):
    unfolded = np.tile(spiral, (CELLS, 1)) if spiral.ndim == 2 and spiral.shape[0] == NAT \
        else spiral
    diff = np.abs(np.asarray(supercell) - unfolded).max()
    print(f"[{tag}] {name}: max|supercell - spiral| = {diff:.3e} on "
          f"max|spiral| = {np.abs(spiral).max():.3e}", flush=True)
    return diff


t0 = time.time()
# -- the spiral's SCF ----------------------------------------------------------
system, pseudos = build(cells.spiral(dataset, hubbard=hubbard,
                                     kind=kind if hubbard else "atomic"))
calc = Calculation(system, pseudos)
result = run_scf(system, pseudos, calculation=calc, **SCF)
rho = np.asarray(result.density)
print(f"[{tag}] spiral SCF converged={result.converged} iters={result.iterations} "
      f"E={result.total_energy:.12f} t={time.time() - t0:.0f}s", flush=True)
print(f"[{tag}] max |m_transverse| = {np.abs(rho[1:3]).max():.3e}, "
      f"max |m_z| = {np.abs(rho[3]).max():.3e}", flush=True)
if np.abs(rho[1:3]).max() < 1.0e-2:
    raise SystemExit(f"[{tag}] the transverse moment collapsed: the check would be a null")
if hubbard:
    ns = np.asarray(result.ns)
    print(f"[{tag}] ns shape {ns.shape} max|ud| {np.abs(ns[1]).max():.3e} "
          f"E_U {result.energy_terms['hubbard']:.6e}", flush=True)

if "energy" in stages:
    e = float(energy_at(Calculation(system, pseudos), state_from_result(result), spinors=True))
    print(f"[{tag}] frozen functional - SCF total = {e - result.total_energy:.3e} Ry", flush=True)

# -- the spiral re-solved at its own (rho, becsum, ns) -------------------------
extra = {}
if calc.is_paw:
    extra["becsum"] = result.becsum
if hubbard:
    extra["ns"] = result.ns
unit, _, eig_u, psi_u = fixed_density_states(system, pseudos, result.density,
                                             conv_thr=SOLVE, **extra)
state_u = frozen(unit, eig_u, psi_u)
w = np.asarray(state_u.weights)[0]
wk = np.asarray(system.kpoints.weights)
print(f"[{tag}] spiral top-band occupation {(w[:, -1] / wk).max():.3e}, "
      f"t={time.time() - t0:.0f}s", flush=True)

# -- the supercell at the unfolded, turned (rho, becsum, ns) -------------------
ssys, spse = build(cells.supercell(dataset, hubbard=hubbard,
                                   kind=kind if hubbard else "atomic"))
scalc = Calculation(ssys, spse)
grid_u, grid_s = unit.basis.dense.grid, scalc.basis.dense.grid
assert grid_s == (grid_u[0], grid_u[1], CELLS * grid_u[2]), (grid_u, grid_s)
lab = unfold_spiral_density(rho, system.spiral_q, (1, 1, CELLS), grid_s)
sextra = {}
if scalc.is_paw:
    sextra["becsum"] = turned_becsum(result.becsum)
if hubbard:
    sextra["ns"] = jnp.asarray(turned_ns(result.ns))
scalc, _, eig_s, psi_s = fixed_density_states(ssys, spse, lab, conv_thr=SOLVE,
                                              calculation=scalc, **sextra)
state_s = frozen(scalc, eig_s, psi_s)
print(f"[{tag}] noncollinear_gga: spiral {getattr(unit, 'noncollinear_gga', None)!r}, "
      f"supercell {getattr(scalc, 'noncollinear_gga', None)!r}; memory_mode "
      f"{getattr(unit, 'memory_mode', None)!r}; displaced table "
      f"{type(unit.cross_augmentation).__name__ if unit.cross_augmentation is not None else None}",
      flush=True)
ws = np.asarray(state_s.weights)[0]
print(f"[{tag}] supercell top-band occupation {(ws[:, -1] / np.asarray(ssys.kpoints.weights)).max():.3e}, "
      f"t={time.time() - t0:.0f}s", flush=True)

# The levels: the four spiral k-points fold onto the supercell's one.
own = np.sort(np.asarray(eig_u).ravel())
levels = np.sort(np.asarray(eig_s).ravel())
nocc = int(round(float(np.asarray(state_u.weights).sum())))
count = nocc * 1 + 8
print(f"[{tag}] lowest {count} levels: max|supercell - folded spiral| = "
      f"{np.abs(levels[:count] - own[:count]).max():.3e} Ry", flush=True)

# What the supercell's states measure against what it was handed (fixes the sense).
if unit.is_ultrasoft:
    own_b = unit.becsum(state_u.wavefunctions, state_u.weights)
    sup_b = scalc.becsum(state_s.wavefunctions, state_s.weights)
    for sense in (-1, +1):
        exp = turned_becsum(own_b, sense)
        d = max(float(np.abs(np.asarray(x) - np.asarray(y)).max())
                for x, y in zip(sup_b, exp) if x is not None)
        print(f"[{tag}] becsum: measured - turned(sense {sense:+d}) = {d:.3e} "
              f"(transverse scale {max(float(np.abs(np.asarray(b)[1:3]).max()) for b in own_b if b is not None):.3e})",
              flush=True)
if hubbard:
    own_ns = unit.occupation_matrix(state_u.wavefunctions, state_u.weights)
    sup_ns = np.asarray(scalc.occupation_matrix(state_s.wavefunctions, state_s.weights))
    for sense in (-1, +1):
        d = np.abs(sup_ns - turned_ns(own_ns, sense)).max()
        print(f"[{tag}] ns: measured - turned(sense {sense:+d}) = {d:.3e}", flush=True)

# -- the derivatives -----------------------------------------------------------
E_REF = float(fe.frozen_energy(Calculation(system, pseudos),
                               system.structure.positions, state_u, spinors=True))
if "force" in stages:
    f_u = compute_forces(Calculation(system, pseudos), state_u).forces
    f_s = compute_forces(scalc, state_s).forces
    print(f"[{tag}] spiral force\n{np.asarray(f_u)}", flush=True)
    report("force", np.asarray(f_u), np.asarray(f_s))
    print(f"t={time.time() - t0:.0f}s", flush=True)

if "stress" in stages:
    s_u = compute_stress(unit, state_u).tensor
    s_s = compute_stress(scalc, state_s).tensor
    print(f"[{tag}] spiral stress\n{np.asarray(s_u)}", flush=True)
    report("stress", np.asarray(s_u), np.asarray(s_s))
    print(f"t={time.time() - t0:.0f}s", flush=True)

if "chunked" in stages:
    # The states as a host store, which is what a streamed SCF hands back on a
    # card in memory mode and what a k-point pool walks: the k-chunked route.
    from defuqumat.forces.chunked import wants_chunks

    host = FrozenState(wavefunctions=np.asarray(state_u.wavefunctions),
                       weights=state_u.weights, eigenvalues=state_u.eigenvalues,
                       entropy=state_u.entropy)
    print(f"[{tag}] host store walks chunks: {wants_chunks(unit, host)}", flush=True)
    try:
        if "force" in stages:
            f_c = np.asarray(compute_forces(Calculation(system, pseudos), host).forces)
            print(f"[{tag}] chunked - single-pass force = {np.abs(f_c - np.asarray(f_u)).max():.3e}",
                  flush=True)
        if "stress" in stages:
            s_c = np.asarray(compute_stress(Calculation(system, pseudos), host).tensor)
            print(f"[{tag}] chunked - single-pass stress = {np.abs(s_c - np.asarray(s_u)).max():.3e}",
                  flush=True)
    except Exception as error:  # what the route does, recorded
        print(f"[{tag}] chunked route: {type(error).__name__}: {str(error)[:300]}", flush=True)
    jax.clear_caches()

if "tab" in stages:
    # The tabulated tables (resident and displaced), forced on the spiral alone
    # with a byte budget below both, against the stored ones on the same states.
    saved_budget = os.environ.get("DEFUQUMAT_AUG_MAX_BYTES")
    os.environ["DEFUQUMAT_AUG_MAX_BYTES"] = "1000"
    try:
        tab = Calculation(system, pseudos)
        print(f"[{tag}] tabulated: {type(tab.augmentation).__name__}, "
              f"{type(tab.cross_augmentation).__name__}", flush=True)
        e_tab = float(fe.frozen_energy(tab, system.structure.positions, state_u, spinors=True))
        print(f"[{tag}] tabulated - stored energy = {e_tab - E_REF:.3e} Ry", flush=True)
        if "force" in stages:
            report("tabulated force against the supercell",
                   np.asarray(compute_forces(tab, state_u).forces), np.asarray(f_s))
        if "stress" in stages:
            report("tabulated stress against the supercell",
                   np.asarray(compute_stress(tab, state_u).tensor), np.asarray(s_s))
    finally:
        if saved_budget is None:
            os.environ.pop("DEFUQUMAT_AUG_MAX_BYTES")
        else:
            os.environ["DEFUQUMAT_AUG_MAX_BYTES"] = saved_budget
    jax.clear_caches()

# -- the controls: the energy unchanged, the derivative broken -----------------
original_positions = DriverCalculation.at_positions
original_strain = DriverCalculation.at_strain


def frozen_cross_positions(self, positions):
    moved = original_positions(self, positions)
    moved.cross_augmentation = self.cross_augmentation
    return moved


def frozen_cross_strain(self, strain, **kw):
    moved = original_strain(self, strain, **kw)
    moved.cross_augmentation = self.cross_augmentation
    return moved


def frozen_wfcu_positions(self, positions):
    moved = original_positions(self, positions)
    moved.wfcU = self.wfcU
    return moved


def frozen_wfcu_strain(self, strain, **kw):
    moved = original_strain(self, strain, **kw)
    moved.wfcU = self.wfcU
    return moved


def control(name, at_positions, at_strain, patch_hubbard=False):
    DriverCalculation.at_positions = at_positions
    DriverCalculation.at_strain = at_strain
    saved = fe.hubbard_energy
    if patch_hubbard:
        fe.hubbard_energy = lambda ns, coefficients: jnp.asarray(0.0)
    try:
        fresh = Calculation(system, pseudos)
        positions = fresh.system.structure.positions
        e = float(fe.frozen_energy(fresh, positions, state_u, spinors=True))
        print(f"[{tag}] control {name}: energy at the reference geometry moved by "
              f"{e - E_REF:.3e} Ry", flush=True)
        if "force" in stages:
            f_c = compute_forces(fresh, state_u).forces
            report(f"control {name} force", np.asarray(f_c), np.asarray(f_s))
        if "stress" in stages:
            s_c = compute_stress(fresh, state_u).tensor
            report(f"control {name} stress", np.asarray(s_c), np.asarray(s_s))
    finally:
        DriverCalculation.at_positions = original_positions
        DriverCalculation.at_strain = original_strain
        fe.hubbard_energy = saved
    jax.clear_caches()


if "ctl-aug" in stages:
    control("cross table frozen", frozen_cross_positions, frozen_cross_strain)
if "ctl-wfcu" in stages:
    control("wfcU frozen", frozen_wfcu_positions, frozen_wfcu_strain)
if "ctl-eu" in stages:
    control("E_U dropped", original_positions, original_strain, patch_hubbard=True)
print(f"[{tag}] done t={time.time() - t0:.0f}s", flush=True)
