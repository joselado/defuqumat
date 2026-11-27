"""Verifier's spiral identity: force and stress against the M-cell supercell at one input.

The method is I20's (and the implementer's), written again for a general cell
(``vcells.py``): the spiral's SCF ``(rho, becsum, ns)`` is handed to a
fixed-density solve of the spiral and, unfolded and turned onto every cell, of
the supercell. The guards are the tree's own (not patched).

    PYTHONPATH=<worktree> py1.sh videntity.py <dataset> <geometry> <kind> <stages>

``stages``: ``force``, ``stress``, ``ctl-aug`` (displaced table frozen),
``ctl-qcart`` (the displaced table rebuilt at the strained G but the
unstrained q), ``ctl-wfcu`` (wfcU frozen), ``dedq`` (dE/dq at the same state).
The SCF state is cached in ``$VERIFY_OUT/<tag>.npz`` so later stages reuse it.
"""
import os
import sys
import time
from pathlib import Path

import defuqumat

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[2]
print("defuqumat from", defuqumat.__file__, flush=True)
assert defuqumat.__file__.startswith(str(WORKTREE)), "not the worktree's defuqumat"

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import defuqumat.forces.energy as fe  # noqa: E402
from defuqumat.forces import compute_forces  # noqa: E402
from defuqumat.forces.energy import FrozenState, energy_at, state_from_result  # noqa: E402
from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.pseudo.augmentation import build_augmentation  # noqa: E402
from defuqumat.scf import Calculation, run_scf  # noqa: E402
from defuqumat.scf.driver import Calculation as DriverCalculation  # noqa: E402
from defuqumat.stress import compute_stress  # noqa: E402
from defuqumat.system import build_system  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_states  # noqa: E402
from defuqumat.workflows.spiral import unfold_spiral_density  # noqa: E402

sys.path.insert(0, str(HERE))
import vcells  # noqa: E402

dataset, name, kind, stages = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")
OUT = Path(os.environ.get("VERIFY_OUT", "/tmp"))
OUT.mkdir(parents=True, exist_ok=True)
hubbard = kind != "none"
_, _, CELLS = vcells.geometry(name)
NAT = len(vcells.geometry(name)[1])
Q = 1.0 / CELLS
BETA = float(os.environ.get("VERIFY_BETA", "0.3"))
DEGAUSS = float(os.environ.get("VERIFY_DEGAUSS", "0.1"))
SCF = dict(conv_thr=float(os.environ.get("VERIFY_CONV", "1e-10")), mixing_beta=BETA,
           max_iterations=int(os.environ.get("VERIFY_MAXITER", "200")))
SOLVE = float(os.environ.get("VERIFY_SOLVE", "1e-10"))
tag = f"{dataset}-{name}-{kind}" + ("" if DEGAUSS == 0.1 else f"-d{DEGAUSS}")
CACHE = OUT / f"{tag}.npz"
#: Fix round: ``VERIFY_TEXTURE=1`` starts the supercell's moments along the
#: turned texture (``vcells.supercell(texture=True)``), so a gradient-corrected
#: supercell takes ``|m|`` as the spiral does rather than the sign of ``m``
#: along a fixed axis. Its supercell numbers are saved apart.
TEXTURE = os.environ.get("VERIFY_TEXTURE") == "1"
SUPER_TAG = tag + ("-texture" if TEXTURE else "")


def build(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(vcells.PSEUDO_DIR / s.pseudo_file)
                    for s in system.structure.species)
    return system, pseudos


def resolved(calc):
    """What a ``Calculation`` resolved, which the input text alone does not say (fix round)."""
    hub = getattr(calc, "hubbard", None)
    return (f"noncollinear_gga {getattr(calc, 'noncollinear_gga', None)!r}, lspinorb "
            f"{getattr(calc, 'lspinorb', None)}, soc_scale {float(calc.system.soc_scale)}, "
            f"paw {calc.is_paw}, hubbard "
            f"{None if hub is None else (hub.projectors, 'lda_plus_u_kind', hub.kind)}, "
            f"sign axis (lsign) {getattr(calc, 'quantization_axis', None)}")


def frozen(calculation, eigenvalues, states):
    eigenvalues = jnp.asarray(eigenvalues)
    weights, levels = calculation.occupations(eigenvalues)
    return FrozenState(wavefunctions=jnp.asarray(states), weights=jnp.asarray(weights),
                       eigenvalues=eigenvalues,
                       entropy=float(levels.get("smearing", 0.0)))


def turn_pair(x, y, j, sense):
    angle = sense * 2.0 * np.pi * Q * j
    c, s = np.cos(angle), np.sin(angle)
    return c * x - s * y, s * x + c * y


def turned_becsum(becsum_, sense=-1):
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
    ns = np.asarray(ns)
    out = np.empty((4, CELLS * NAT) + ns.shape[2:], dtype=complex)
    for j in range(CELLS):
        phase = np.exp(sense * 2j * np.pi * Q * j)
        for a in range(NAT):
            out[0, NAT * j + a], out[3, NAT * j + a] = ns[0, a], ns[3, a]
            out[1, NAT * j + a] = phase * ns[1, a]
            out[2, NAT * j + a] = np.conj(phase) * ns[2, a]
    return out


def report(label, spiral, supercell, tile=False):
    spiral = np.asarray(spiral)
    unfolded = np.tile(spiral, (CELLS, 1)) if tile else spiral
    diff = np.abs(np.asarray(supercell) - unfolded).max()
    print(f"[{tag}] {label}: max|supercell - spiral| = {diff:.3e} on "
          f"max|spiral| = {np.abs(spiral).max():.3e}", flush=True)
    return diff


t0 = time.time()
system, pseudos = build(vcells.spiral(dataset, name, hubbard=hubbard, kind=kind,
                                      conv_thr=SCF["conv_thr"], beta=BETA,
                                      degauss=DEGAUSS))
print(f"[{tag}] spiral_q {system.spiral_q}, q_cart (2pi/alat) "
      f"{np.asarray(system.spiral_q) @ np.asarray(system.cell.bg_2pi_alat)}", flush=True)
if CACHE.exists():
    data = np.load(CACHE, allow_pickle=True)
    rho = data["rho"]
    extra = {}
    if "becsum" in data:
        # Saved as an object array, one entry per species: back to numbers.
        extra["becsum"] = tuple(jnp.asarray(np.array(b.tolist())) for b in data["becsum"])
    if "ns" in data:
        extra["ns"] = jnp.asarray(data["ns"])
    print(f"[{tag}] SCF state read from {CACHE}", flush=True)
else:
    calc = Calculation(system, pseudos)
    print(f"[{tag}] spiral resolved: {resolved(calc)}", flush=True)
    result = run_scf(system, pseudos, calculation=calc, **SCF)
    rho = np.asarray(result.density)
    print(f"[{tag}] spiral SCF converged={result.converged} iters={result.iterations} "
          f"E={result.total_energy:.12f} t={time.time() - t0:.0f}s", flush=True)
    extra, save = {}, {"rho": rho}
    if calc.is_paw:
        extra["becsum"] = result.becsum
        save["becsum"] = np.array([np.asarray(b) for b in result.becsum], dtype=object)
    if hubbard:
        extra["ns"] = result.ns
        save["ns"] = np.asarray(result.ns)
        print(f"[{tag}] E_U {result.energy_terms['hubbard']:.6e}, max|ns_ud| "
              f"{np.abs(np.asarray(result.ns)[1]).max():.3e}", flush=True)
    np.savez(CACHE, **save)
    if "energy" in stages:
        e = float(energy_at(Calculation(system, pseudos), state_from_result(result),
                            spinors=True))
        print(f"[{tag}] frozen functional - SCF total = {e - result.total_energy:.3e} Ry",
              flush=True)
print(f"[{tag}] max |m_transverse| = {np.abs(rho[1:3]).max():.3e}, "
      f"max |m_z| = {np.abs(rho[3]).max():.3e}", flush=True)
if np.abs(rho[1:3]).max() < 1.0e-2:
    raise SystemExit(f"[{tag}] the transverse moment collapsed: the check would be a null")
if "scf" in stages and len(stages) == 1:
    raise SystemExit(0)

unit, _, eig_u, psi_u = fixed_density_states(system, pseudos, jnp.asarray(rho),
                                             conv_thr=SOLVE, **extra)
state_u = frozen(unit, eig_u, psi_u)
print(f"[{tag}] spiral resolved: {resolved(unit)}", flush=True)
w = np.asarray(state_u.weights)[0]
wk = np.asarray(system.kpoints.weights)
print(f"[{tag}] spiral top-band occupation {(w[:, -1] / wk).max():.3e}, "
      f"t={time.time() - t0:.0f}s", flush=True)

need_super = any(s in stages for s in ("force", "stress"))
if need_super:
    ssys, spse = build(vcells.supercell(dataset, name, hubbard=hubbard, kind=kind,
                                        degauss=DEGAUSS, texture=TEXTURE))
    scalc = Calculation(ssys, spse)
    grid_u, grid_s = unit.basis.dense.grid, scalc.basis.dense.grid
    assert grid_s == (grid_u[0], grid_u[1], CELLS * grid_u[2]), (grid_u, grid_s)
    lab = unfold_spiral_density(rho, system.spiral_q, (1, 1, CELLS), grid_s)
    sextra = {}
    if scalc.is_paw:
        sextra["becsum"] = turned_becsum(extra["becsum"])
    if hubbard:
        sextra["ns"] = jnp.asarray(turned_ns(extra["ns"]))
    scalc, _, eig_s, psi_s = fixed_density_states(ssys, spse, lab, conv_thr=SOLVE,
                                                  calculation=scalc, **sextra)
    state_s = frozen(scalc, eig_s, psi_s)
    print(f"[{tag}] supercell resolved: {resolved(scalc)}", flush=True)
    ws = np.asarray(state_s.weights)[0]
    print(f"[{tag}] supercell top-band occupation "
          f"{(ws[:, -1] / np.asarray(ssys.kpoints.weights)).max():.3e}, "
          f"t={time.time() - t0:.0f}s", flush=True)
    own = np.sort(np.asarray(eig_u).ravel())
    levels = np.sort(np.asarray(eig_s).ravel())
    nocc = int(round(float(np.asarray(state_u.weights).sum())))
    count = nocc + 6
    print(f"[{tag}] lowest {count} levels: max|supercell - folded spiral| = "
          f"{np.abs(levels[:count] - own[:count]).max():.3e} Ry", flush=True)
    if unit.is_ultrasoft:
        own_b = unit.becsum(state_u.wavefunctions, state_u.weights)
        sup_b = scalc.becsum(state_s.wavefunctions, state_s.weights)
        for sense in (-1, +1):
            exp = turned_becsum(own_b, sense)
            d = max(float(np.abs(np.asarray(x) - np.asarray(y)).max())
                    for x, y in zip(sup_b, exp) if x is not None)
            print(f"[{tag}] becsum: measured - turned(sense {sense:+d}) = {d:.3e}",
                  flush=True)
            if sense == -1:
                # Where the miss sits: per channel (n, m_x, m_y, m_z) and the
                # (i, j) projector pair carrying the largest entry.
                for x, y in zip(sup_b, exp):
                    if x is None:
                        continue
                    miss = np.abs(np.asarray(x) - np.asarray(y))
                    per_channel = miss.reshape(miss.shape[0], -1).max(axis=1)
                    where = np.unravel_index(int(np.argmax(miss)), miss.shape)
                    print(f"[{tag}]   per channel {np.array2string(per_channel, precision=2)}; "
                          f"largest at (channel, atom, i, j) = {where}, of "
                          f"{np.abs(np.asarray(y)[where[0]]).max():.3e} in that channel",
                          flush=True)
    if hubbard:
        own_ns = unit.occupation_matrix(state_u.wavefunctions, state_u.weights)
        sup_ns = np.asarray(scalc.occupation_matrix(state_s.wavefunctions, state_s.weights))
        for sense in (-1, +1):
            d = np.abs(sup_ns - turned_ns(own_ns, sense)).max()
            print(f"[{tag}] ns: measured - turned(sense {sense:+d}) = {d:.3e}", flush=True)

results = {}
if "force" in stages:
    f_u = np.asarray(compute_forces(Calculation(system, pseudos), state_u).forces)
    f_s = np.asarray(compute_forces(scalc, state_s).forces)
    print(f"[{tag}] spiral force\n{f_u}", flush=True)
    report("force", f_u, f_s, tile=True)
    results["f_s"] = f_s
    print(f"t={time.time() - t0:.0f}s", flush=True)
    jax.clear_caches()

if "stress" in stages:
    s_u = np.asarray(compute_stress(unit, state_u).tensor)
    s_s = np.asarray(compute_stress(scalc, state_s).tensor)
    print(f"[{tag}] spiral stress\n{s_u}", flush=True)
    print(f"[{tag}] supercell stress\n{s_s}", flush=True)
    report("stress", s_u, s_s)
    results["s_s"] = s_s
    results["s_u"] = s_u
    np.savez(OUT / f"{SUPER_TAG}-stress.npz", s_u=s_u, s_s=s_s)
    print(f"t={time.time() - t0:.0f}s", flush=True)
    jax.clear_caches()

if "dedq" in stages:
    from defuqumat.forces.spiral import compute_spiral_gradient

    g = compute_spiral_gradient(Calculation(system, pseudos), state_u)
    volume = float(system.cell.volume)
    qc = np.asarray(system.spiral_q) @ np.asarray(system.cell.bg_2pi_alat)
    print(f"[{tag}] dE/dq (lattice) {g.gradient}, (2pi/alat) {g.gradient_cartesian}, "
          f"E {g.total_energy:.12f}", flush=True)
    outer = np.outer(qc, g.gradient_cartesian) / volume
    print(f"[{tag}] (1/V) q_a dE/dq_b (Ry/bohr^3)\n{outer}", flush=True)
    np.savez(OUT / f"{tag}-dedq.npz", gradient=g.gradient,
             gradient_cartesian=g.gradient_cartesian, outer=outer)
    jax.clear_caches()

if "stress-alt" in stages:
    # The spiral's stress alone, compared with the supercell's and the spiral's
    # own from an earlier run of this script, and with (1/V) q (x) dE/dq. Run
    # with ``qcart.patch`` applied and ``VERIFY_Q_CARTESIAN=1`` for the
    # q-fixed-in-cartesian convention.
    saved = np.load(OUT / f"{SUPER_TAG}-stress.npz")
    s_alt = np.asarray(compute_stress(unit, state_u).tensor)
    print(f"[{tag}] VERIFY_Q_CARTESIAN={os.environ.get('VERIFY_Q_CARTESIAN')!r}; "
          f"stress\n{s_alt}", flush=True)
    report("stress (this convention) against the supercell", s_alt, saved["s_s"])
    shift = s_alt - saved["s_u"]
    print(f"[{tag}] this convention - q fixed in lattice units\n{shift}", flush=True)
    if (OUT / f"{tag}-dedq.npz").exists():
        outer = np.load(OUT / f"{tag}-dedq.npz")["outer"]
        for label, guess in (("-(1/V) q_a g_b", -outer), ("-(1/V) sym(q g)", -0.5 * (outer + outer.T))):
            print(f"[{tag}] {label}: max|shift - prediction| = "
                  f"{np.abs(shift - guess).max():.3e} on max|prediction| "
                  f"{np.abs(guess).max():.3e}", flush=True)
    jax.clear_caches()

REFERENCE = OUT / f"{SUPER_TAG}-reference.npz"
if results:
    previous = dict(np.load(REFERENCE)) if REFERENCE.exists() else {}
    previous.update({k: v for k, v in results.items() if k in ("f_s", "s_s")})
    np.savez(REFERENCE, **previous)
elif REFERENCE.exists():
    results = dict(np.load(REFERENCE))
    print(f"[{tag}] supercell force/stress read from {REFERENCE}: {sorted(results)}",
          flush=True)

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


def qcart_cross_strain(self, strain, **kw):
    """The displaced table at the strained ``G`` but the unstrained ``q``."""
    moved = original_strain(self, strain, **kw)
    moved.cross_augmentation = build_augmentation(
        self.pseudos, moved.system.structure, moved.system.cell, self.spiral_dense,
        shift=-jnp.asarray(self.spiral_qcart, dtype=moved.system.cell.bg.dtype),
        scanned=self.memory_mode == "memory",
        shift_extent=float(np.linalg.norm(self.spiral_qcart)))
    return moved


def frozen_wfcu_positions(self, positions):
    moved = original_positions(self, positions)
    moved.wfcU = self.wfcU
    return moved


def frozen_wfcu_strain(self, strain, **kw):
    moved = original_strain(self, strain, **kw)
    moved.wfcU = self.wfcU
    return moved


def control(label, at_positions, at_strain):
    DriverCalculation.at_positions = at_positions
    DriverCalculation.at_strain = at_strain
    try:
        fresh = Calculation(system, pseudos)
        e_ref = float(fe.frozen_energy(Calculation(system, pseudos),
                                       system.structure.positions, state_u, spinors=True))
        e = float(fe.frozen_energy(fresh, fresh.system.structure.positions, state_u,
                                   spinors=True))
        print(f"[{tag}] control {label}: energy at the reference moved by {e - e_ref:.3e} Ry",
              flush=True)
        if "f_s" in results:
            report(f"control {label} force",
                   np.asarray(compute_forces(fresh, state_u).forces), results["f_s"], tile=True)
        if "s_s" in results:
            report(f"control {label} stress",
                   np.asarray(compute_stress(fresh, state_u).tensor), results["s_s"])
    finally:
        DriverCalculation.at_positions = original_positions
        DriverCalculation.at_strain = original_strain
    jax.clear_caches()


if "ctl-aug" in stages:
    control("displaced table frozen", frozen_cross_positions, frozen_cross_strain)
if "ctl-qcart" in stages:
    control("displaced table at unstrained q", original_positions, qcart_cross_strain)
if "ctl-wfcu" in stages:
    control("wfcU frozen", frozen_wfcu_positions, frozen_wfcu_strain)
print(f"[{tag}] done t={time.time() - t0:.0f}s", flush=True)
