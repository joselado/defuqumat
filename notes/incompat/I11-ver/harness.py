"""Adversarial checks of the re-landed I10 and I11 (branch nc/strain-spinor, 64bd9240).

One arm per call, run from the worktree root under the one-python wrapper:

    py1.sh notes/incompat/I11-ver/harness.py floor
    py1.sh notes/incompat/I11-ver/harness.py afm
    py1.sh notes/incompat/I11-ver/harness.py h3
    py1.sh notes/incompat/I11-ver/harness.py o2
    py1.sh notes/incompat/I11-ver/harness.py spinrot
    py1.sh notes/incompat/I11-ver/harness.py wedge
    py1.sh notes/incompat/I11-ver/harness.py se <tag>      (I11_TR2, VER_CONV set the loop)
    py1.sh notes/incompat/I11-ver/harness.py front

``VER_ROOT`` puts another copy of the package first on ``sys.path`` (the old
commit 853731e0 extracted with ``git archive``); the data stay the worktree's.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np

WORKTREE = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("VER_ROOT", WORKTREE))
sys.path.insert(0, str(ROOT))

import defuqumat  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
assert str(Path(defuqumat.__file__).resolve()).startswith(str(ROOT.resolve())), "wrong package"

import jax.numpy as jnp  # noqa: E402

from defuqumat.io.pwin import read_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.response.elastic import elastic_constants  # noqa: E402
from defuqumat.response.electrostriction import refined_states  # noqa: E402
from defuqumat.response.strain import strain_response, strain_tangent  # noqa: E402
from defuqumat.scf import Calculation, run_scf  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

CASES = WORKTREE / "tests" / "data" / "qe"
PSEUDO = WORKTREE / "tests" / "data" / "pseudo"
OUT = Path(os.environ.get("VER_OUT", Path(__file__).resolve().parent / "out"))
OUT.mkdir(parents=True, exist_ok=True)

IDENTITY = {"tr2": float(os.environ.get("I11_TR2", "1e-24")), "threshold": 1.0e-12}
CONV = float(os.environ.get("VER_CONV", "1e-12"))
UNPOLARIZED = {"nspin": 2, "tot_magnetization": 0.0,
               "starting_magnetization": {(1,): 0.0}}
WHOLE = {"memory_mode": "speed"}


def relative(ours, reference):
    ours, reference = np.asarray(ours), np.asarray(reference)
    return float(np.abs(ours - reference).max() / np.abs(reference).max())


def inputs(case, drop=(), **overrides):
    parsed = read_pw_input(CASES / f"{case}.in")
    for key in drop:
        parsed.namelists["system"].pop(key, None)
    parsed.namelists["system"].update(overrides)
    system = build_system(parsed)
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return system, pseudos


def converged(system, pseudos, conv_thr=None, options=None, **scf):
    calculation = Calculation(system, pseudos, **(options or WHOLE))
    t0 = time.time()
    result = run_scf(system, pseudos, calculation=calculation,
                     conv_thr=CONV if conv_thr is None else conv_thr,
                     max_iterations=300, **scf)
    print(f"  scf: converged={result.converged} E={result.total_energy:.14f} "
          f"iterations={getattr(result, 'iterations', '?')} in {time.time() - t0:.1f} s",
          flush=True)
    assert result.converged
    return calculation, result


def respond(calculation, result, psi=None, eigenvalues=None, **extra):
    if psi is None:
        eigenvalues, psi = refined_states(calculation, result)
    t0 = time.time()
    response = strain_response(calculation, psi, eigenvalues,
                               jnp.asarray(result.density), result.becsum,
                               **{**IDENTITY, **extra})
    history = response.history
    print(f"  response: converged={response.converged} passes={len(history)} "
          f"last |ddv|^2={history[-1]:.3e} in {time.time() - t0:.1f} s", flush=True)
    assert response.converged
    return response, psi, eigenvalues


def ratio(density):
    d = np.asarray(density)
    return float(np.abs(d[0] - d[1]).max() / np.abs(d[0] + d[1]).max())


def guard_reads(calculation, density):
    from defuqumat.response.elastic import _require_a_measured_spin_state
    try:
        _require_a_measured_spin_state(calculation, density)
        return "passes"
    except NotImplementedError as error:
        return "REFUSES (" + str(error)[:70] + "...)"


# -- 3. the antiferromagnet guard ---------------------------------------------


def arm_floor():
    """max|n_up - n_down|/max n of a nonmagnetic nspin = 2 cell, against the 1e-8 floor."""
    from defuqumat.response.elastic import MAGNETIZATION_TOLERANCE
    print(f"floor: MAGNETIZATION_TOLERANCE = {MAGNETIZATION_TOLERANCE:g}", flush=True)
    for start in (0.0, 0.5):
        for conv in (1e-6, 1e-8, 1e-10, 1e-12):
            if start == 0.0 and conv in (1e-8, 1e-10):
                continue
            system, pseudos = inputs("si-electrostriction", **{
                **UNPOLARIZED, "starting_magnetization": {(1,): start}})
            calculation, result = converged(system, pseudos, conv_thr=conv)
            r = ratio(result.density)
            print(f"floor si start={start} conv_thr={conv:g}: ratio {r:.3e} -> "
                  f"guard {guard_reads(calculation, result.density)}", flush=True)
    # The walked route, zero start.
    system, pseudos = inputs("si-electrostriction", **UNPOLARIZED)
    calculation, result = converged(system, pseudos, conv_thr=1e-8,
                                    options={"memory_mode": "memory", "k_batch": 1})
    print(f"floor si walked start=0 conv_thr=1e-8: ratio {ratio(result.density):.3e} -> "
          f"guard {guard_reads(calculation, result.density)}", flush=True)
    # The boundary, on a synthetic pair around the tolerance.
    rng = np.random.default_rng(1)
    half = rng.random((4, 4, 4)) + 1.0
    scale = float(np.abs(2 * half).max())
    for factor in (0.99, 1.01):
        bump = np.zeros_like(half)
        bump[0, 0, 0] = 0.5 * factor * MAGNETIZATION_TOLERANCE * scale
        pair = np.stack([half + bump, half - bump])
        print(f"floor boundary {factor} x tolerance: ratio {ratio(pair):.4e} -> "
              f"guard {guard_reads(calculation, pair)}", flush=True)
    # density=None: what the guard does without a density.
    print(f"floor density=None: guard {guard_reads(calculation, None)}", flush=True)


def central(system, pseudos, result, component, step, what="density"):
    tangent = strain_tangent(*component)
    out = []
    for sign in (1, -1):
        moved = Calculation(system, pseudos, **WHOLE).at_strain(sign * step * tangent)
        again = run_scf(system, pseudos, calculation=moved, conv_thr=1e-12,
                        max_iterations=300, starting_density=result.density,
                        starting_wavefunctions=result.wavefunctions)
        assert again.converged
        out.append(again)
    if what == "density":
        return (np.asarray(out[0].density) - np.asarray(out[1].density)) / (2 * step)
    return [(np.asarray(out[0].eigenvalues), np.asarray(out[1].eigenvalues))]


def cut_gaps(calculation, eigenvalues):
    from defuqumat.response.sternheimer import occupied_counts
    counts = occupied_counts(calculation)
    e = np.asarray(eigenvalues)
    e = e if e.ndim == 3 else e[None]
    for spin, count in enumerate(counts):
        if count >= e.shape[2]:
            print(f"  channel {spin}: {count} occupied, no empty band computed", flush=True)
            continue
        gap = (e[spin, :, count] - e[spin, :, count - 1]).min()
        print(f"  channel {spin}: {count} occupied, smallest gap at the cut {gap:.4f} Ry",
              flush=True)


def magnet_against_difference(name, system, pseudos, components, step=3e-3,
                              eigen_component=None):
    calculation, result = converged(system, pseudos)
    cut_gaps(calculation, result.eigenvalues)
    print(f"{name}: max|n_up - n_down|/max n = {ratio(result.density):.3e}; "
          f"elastic guard {guard_reads(calculation, result.density)}", flush=True)
    response, psi, eigenvalues = respond(calculation, result)
    for component in components:
        difference = central(system, pseudos, result, component, step)
        ours = np.asarray(response.drho[component])
        for spin in range(2):
            print(f"{name} drho {component} spin {spin}: "
                  f"{relative(ours[spin], difference[spin]):.3e} "
                  f"(|fd| max {np.abs(difference[spin]).max():.3e})", flush=True)
    if eigen_component is not None:
        (plus, minus), = central(system, pseudos, result, eigen_component, step, "eig")
        plus = plus if plus.ndim == 3 else plus[None]
        minus = minus if minus.ndim == 3 else minus[None]
        fd = (plus - minus) / (2 * step)
        ours = np.asarray(response.deigenvalues[eigen_component])
        nocc = ours.shape[-1]
        fd = fd[..., :nocc]
        # Up to a common constant (the average potential): subtract band 0 of channel 0, k 0.
        a = ours - ours[0, 0, 0]
        b = fd - fd[0, 0, 0]
        from defuqumat.response.sternheimer import occupied_counts
        counts = occupied_counts(calculation)
        for spin, count in enumerate(counts):
            occ = slice(0, count)
            print(f"{name} deig {eigen_component} spin {spin} occupied: "
                  f"max |ours - fd| {np.abs(a[spin][:, occ] - b[spin][:, occ]).max():.3e} "
                  f"of max |fd| {np.abs(b[spin][:, occ]).max():.3e}", flush=True)
            if count < nocc:
                print(f"{name} deig {eigen_component} spin {spin} padded bands "
                      f"{count}..{nocc - 1}: ours {a[spin][:, count:].ravel()[:4]} "
                      f"fd {b[spin][:, count:].ravel()[:4]}", flush=True)
    return calculation, result, response


def arm_afm():
    """A real antiferromagnet at fixed occupations: guard and strain response."""
    system, pseudos = inputs("h-chain-afm", drop=("smearing", "degauss"),
                             occupations="fixed", tot_magnetization=0.0, nbnd=4)
    calculation, result, response = magnet_against_difference(
        "afm", system, pseudos, [(2, 2), (0, 2), (0, 0)])
    try:
        elastic_constants(calculation, None, np.asarray(result.eigenvalues),
                          result.density, response)
        print("afm: elastic_constants RAN (not refused)", flush=True)
    except NotImplementedError as error:
        print(f"afm: elastic_constants refused: {str(error)[:120]}", flush=True)


def arm_h3():
    # nbnd = 4: the default of 2 leaves no band above the majority cut.
    system, pseudos = inputs("h3-chain-lsda-fixed", nbnd=4)
    magnet_against_difference("h3", system, pseudos, [(2, 2), (0, 2), (0, 0)],
                              eigen_component=(2, 2))


def arm_o2():
    """O2: three more components, and the channel swap (tot_magnetization = -2)."""
    system, pseudos = inputs("o2-fixed-lsda", nosym=True, noinv=True)
    calculation, result, response = magnet_against_difference(
        "o2", system, pseudos, [(0, 0), (1, 2), (0, 1)])
    swapped_system, _ = inputs("o2-fixed-lsda", nosym=True, noinv=True,
                               tot_magnetization=-2.0,
                               starting_magnetization={(1,): -0.5})
    calc2, result2 = converged(swapped_system, pseudos)
    cut_gaps(calc2, result2.eigenvalues)
    print(f"o2 swapped: ground density, channels swapped: "
          f"{relative(np.asarray(result2.density)[::-1], result.density):.3e}", flush=True)
    swapped, _, _ = respond(calc2, result2)
    for component in [(0, 2), (0, 0), (2, 2)]:
        a = np.asarray(swapped.drho[component])[::-1]
        b = np.asarray(response.drho[component])
        print(f"o2 swapped drho {component}, channels swapped back: {relative(a, b):.3e}",
              flush=True)
    a = np.asarray(swapped.deigenvalues)
    b = np.asarray(response.deigenvalues)
    print(f"o2 swapped deig (channel 1 vs 0 of the original, majority): "
          f"{relative(a[:, :, 1], b[:, :, 0]):.3e}", flush=True)


# -- 2. the spinor with its spin turned ---------------------------------------


def arm_spinrot():
    system, pseudos = inputs("si-electrostriction", noncolin=True)
    calculation, result = converged(system, pseudos)
    eigenvalues, psi = refined_states(calculation, result)
    psi = jnp.asarray(psi)
    npwx = psi.shape[-1] // 2
    up = np.asarray(jnp.sum(jnp.abs(psi[..., :npwx]) ** 2, axis=-1))
    nocc = 8
    print(f"spinrot: up weight of the occupied spinors, min {up[..., :nocc].min():.3e} "
          f"max {up[..., :nocc].max():.3e} (0 or 1 means pure up/down)", flush=True)
    base, _, _ = respond(calculation, result, psi, eigenvalues)
    c_base = elastic_constants(calculation, psi, eigenvalues, result.density, base)
    a = 0.6 * np.exp(0.7j)
    b = 0.8 * np.exp(-1.9j)
    rotated = jnp.concatenate([a * psi[..., :npwx] + b * psi[..., npwx:],
                               -np.conj(b) * psi[..., :npwx] + np.conj(a) * psi[..., npwx:]],
                              axis=-1)
    turned, _, _ = respond(calculation, result, rotated, eigenvalues)
    c_turned = elastic_constants(calculation, rotated, eigenvalues, result.density, turned)
    dr_t = np.asarray([[np.asarray(turned.drho[i, j]) for j in range(3)] for i in range(3)])
    dr_b = np.asarray([[np.asarray(base.drho[i, j]) for j in range(3)] for i in range(3)])
    print(f"spinrot: drho {relative(dr_t, dr_b):.3e}", flush=True)
    dv_t = np.asarray([[np.asarray(turned.dvscf[i, j]) for j in range(3)] for i in range(3)])
    dv_b = np.asarray([[np.asarray(base.dvscf[i, j]) for j in range(3)] for i in range(3)])
    print(f"spinrot: dvscf {relative(dv_t, dv_b):.3e}", flush=True)
    print(f"spinrot: deig {relative(np.sort(turned.deigenvalues, axis=-1), np.sort(base.deigenvalues, axis=-1)):.3e}",
          flush=True)
    print(f"spinrot: C_ijkl {relative(c_turned.tensor, c_base.tensor):.3e} "
          f"(C11 {c_turned.voigt[0, 0]:.11f} against {c_base.voigt[0, 0]:.11f} GPa)",
          flush=True)
    # The control: the rotated states with the unrotated dpsi, a tangent in the
    # wrong spin frame, which the comparison must see.
    from dataclasses import replace
    mixed = replace(turned, dpsi=base.dpsi)
    c_mixed = elastic_constants(calculation, rotated, eigenvalues, result.density, mixed)
    print(f"spinrot control: rotated states with the unrotated dpsi: C_ijkl "
          f"{relative(c_mixed.tensor, c_base.tensor):.3e}", flush=True)


# -- not on the list: the symmetry-reduced k-set ------------------------------


def arm_wedge():
    """si-strain-wedge (symmetry on): nspin = 2 and the spinor against nspin = 1."""
    arms = {}
    for regime, overrides in (("one", {}), ("two", UNPOLARIZED),
                              ("spinor", {"noncolin": True})):
        system, pseudos = inputs("si-strain-wedge", **overrides)
        calculation, result = converged(system, pseudos)
        print(f"wedge {regime}: nks={calculation.system.kpoints.nk} "
              f"nsym={calculation.symmetries.nsym}", flush=True)
        response, _, _ = respond(calculation, result)
        arms[regime] = response
    one, two, spinor = arms["one"], arms["two"], arms["spinor"]

    def stack(r, name):
        return np.asarray([[np.asarray(getattr(r, name)[i, j]) for j in range(3)]
                           for i in range(3)])

    d1, d2, ds = stack(one, "drho"), stack(two, "drho"), stack(spinor, "drho")
    print(f"wedge two: drho (sum) {relative(d2.sum(axis=2), d1[:, :, 0]):.3e}, "
          f"dvscf {max(relative(stack(two, 'dvscf')[:, :, s], stack(one, 'dvscf')[:, :, 0]) for s in range(2)):.3e}, "
          f"deig {max(relative(np.asarray(two.deigenvalues)[:, :, s], np.asarray(one.deigenvalues)[:, :, 0]) for s in range(2)):.3e}",
          flush=True)
    doubled = np.sort(np.repeat(np.asarray(one.deigenvalues)[:, :, 0], 2, axis=-1), axis=-1)
    print(f"wedge spinor: drho {relative(ds[:, :, 0], d1[:, :, 0]):.3e}, "
          f"dvscf {relative(stack(spinor, 'dvscf')[:, :, 0], stack(one, 'dvscf')[:, :, 0]):.3e}, "
          f"deig {relative(np.sort(np.asarray(spinor.deigenvalues)[:, :, 0], axis=-1), doubled):.3e}",
          flush=True)


def arm_se(tag="cur"):
    system, pseudos = inputs("se-trigonal-soc")
    calculation, result = converged(system, pseudos)
    response, psi, eigenvalues = respond(calculation, result)
    t0 = time.time()
    constants = elastic_constants(calculation, psi, eigenvalues, result.density, response)
    tensor = constants.tensor
    print(f"se-{tag}: elastic in {time.time() - t0:.1f} s; tr2={IDENTITY['tr2']:g} "
          f"conv_thr={CONV:g}; C_1111 C_1212 C_3333 (Ry/bohr^3) = "
          f"{tensor[0, 0, 0, 0]:.10e} {tensor[0, 1, 0, 1]:.10e} {tensor[2, 2, 2, 2]:.10e}",
          flush=True)
    print(f"se-{tag}: history {' '.join(f'{h:.2e}' for h in response.history)}", flush=True)
    reference = 6.5210793358e-3   # the five-point value of the record (logs/compare.log)
    print(f"se-{tag}: against the five-point {reference:.10e}: "
          f"{abs(tensor[0, 0, 0, 0] - reference) / reference:.2e}", flush=True)
    np.savez(OUT / f"se-{tag}.npz", tensor=tensor, history=np.asarray(response.history),
             energy=result.total_energy)


def arm_floor14():
    """Si started with a moment, at conv_thr 1e-12, 1e-13 and 1e-14: a floor or the stop?"""
    for conv in (1e-12, 1e-13, 1e-14):
        system, pseudos = inputs("si-electrostriction", **{
            **UNPOLARIZED, "starting_magnetization": {(1,): 0.5}})
        try:
            calculation, result = converged(system, pseudos, conv_thr=conv)
        except AssertionError:
            print(f"floor14 conv_thr={conv:g}: the SCF did not converge", flush=True)
            continue
        print(f"floor14 si start=0.5 conv_thr={conv:g}: ratio {ratio(result.density):.3e} "
              f"-> guard {guard_reads(calculation, result.density)}", flush=True)


def arm_h3sym():
    """h3 with its symmetry on (a reduced k-set) against the nosym response, per channel."""
    runs = {}
    for label, drop in (("nosym", ()), ("sym", ("nosym", "noinv"))):
        system, pseudos = inputs("h3-chain-lsda-fixed", drop=drop, nbnd=4)
        calculation, result = converged(system, pseudos)
        print(f"h3sym {label}: nk={calculation.system.kpoints.nk} "
              f"nsym={calculation.symmetries.nsym} grid={np.asarray(result.density).shape}",
              flush=True)
        response, _, _ = respond(calculation, result)
        runs[label] = (calculation, result, response)
    (c0, r0, a), (c1, r1, b) = runs["nosym"], runs["sym"]
    same_grid = np.asarray(r0.density).shape == np.asarray(r1.density).shape
    print(f"h3sym: ground density {relative(r1.density, r0.density) if same_grid else 'grids differ'}",
          flush=True)
    for component in [(2, 2), (0, 2), (0, 0), (0, 1)]:
        x, y = np.asarray(b.drho[component]), np.asarray(a.drho[component])
        if same_grid:
            print(f"h3sym drho {component}: " + ", ".join(
                f"spin {s} {relative(x[s], y[s]):.3e}" for s in range(2)), flush=True)
        else:
            rho0, rho1 = np.asarray(r0.density), np.asarray(r1.density)
            inv0 = [float(np.sum(y[s] * rho0[s])) / y[s].size for s in range(2)]
            inv1 = [float(np.sum(x[s] * rho1[s])) / x[s].size for s in range(2)]
            print(f"h3sym contraction {component}: nosym {inv0} sym {inv1}", flush=True)


def arm_spinorc11():
    """The Si spinor's strain response and C_11, for a mutated tree (VER_ROOT)."""
    system, pseudos = inputs("si-electrostriction", noncolin=True)
    calculation, result = converged(system, pseudos)
    response, psi, eigenvalues = respond(calculation, result)
    constants = elastic_constants(calculation, psi, eigenvalues, result.density, response)
    print(f"spinorc11: C11 {constants.voigt[0, 0]:.11f} GPa against the identity's "
          f"209.37742939644: {abs(constants.voigt[0, 0] - 209.37742939644) / 209.37742939644:.2e}",
          flush=True)


def arm_h3step():
    """h3's axial (2,2) drho against central differences at three steps.

    Truncation falls as h^2 and SCF noise grows as 1/h; a response error stays.
    """
    system, pseudos = inputs("h3-chain-lsda-fixed", nbnd=4)
    calculation, result = converged(system, pseudos)
    response, _, _ = respond(calculation, result)
    ours = np.asarray(response.drho[2, 2])
    for step in (1.5e-3, 3e-3, 6e-3):
        difference = central(system, pseudos, result, (2, 2), step)
        print(f"h3step h={step:g}: " + ", ".join(
            f"spin {s} {relative(ours[s], difference[s]):.3e}" for s in range(2)),
            flush=True)


def arm_pawhist():
    """The PAW loop at nspin = 1 and 2, pass by pass: is 13 against 12 the criterion?

    ``ddv_scf`` divides by the square of the vector's length, so two equal
    channels read half of one; the ratio per pass says whether that is all.
    """
    histories = {}
    for regime, overrides in (("one", {}), ("two", UNPOLARIZED)):
        system, pseudos = inputs("si-paw-nosym", **overrides)
        calculation, result = converged(system, pseudos)
        response, _, _ = respond(calculation, result)
        histories[regime] = np.asarray(response.history)
    one, two = histories["one"], histories["two"]
    n = min(len(one), len(two))
    print("pawhist: pass, nspin=1, nspin=2, ratio two/one", flush=True)
    for i in range(max(len(one), len(two))):
        a = one[i] if i < len(one) else float("nan")
        b = two[i] if i < len(two) else float("nan")
        print(f"pawhist: {i + 1:2d} {a:.3e} {b:.3e} {b / a:.3f}", flush=True)
    print(f"pawhist: passes {len(one)} and {len(two)}; mean ratio over the common "
          f"{n}: {np.mean(two[:n] / one[:n]):.3f}", flush=True)


def arm_front():
    """Calculator.get_elastic_constants on the Si spinor, the front door."""
    from defuqumat import Calculator
    system, pseudos = inputs("si-electrostriction", noncolin=True)
    calc = Calculator(system, pseudos, conv_thr=1e-12)
    t0 = time.time()
    constants = calc.get_elastic_constants()
    print(f"front spinor: C11 {constants.voigt[0, 0]:.8f} C12 {constants.voigt[0, 1]:.8f} "
          f"C44 {constants.voigt[3, 3]:.8f} GPa in {time.time() - t0:.1f} s", flush=True)
    system1, pseudos1 = inputs("si-electrostriction")
    one = Calculator(system1, pseudos1, conv_thr=1e-12).get_elastic_constants()
    print(f"front nspin=1: C11 {one.voigt[0, 0]:.8f}; spinor against nspin=1 "
          f"{relative(constants.voigt, one.voigt):.2e}", flush=True)


if __name__ == "__main__":
    what = sys.argv[1]
    {"floor": arm_floor, "afm": arm_afm, "h3": arm_h3, "o2": arm_o2,
     "spinrot": arm_spinrot, "wedge": arm_wedge, "front": arm_front,
     "pawhist": arm_pawhist, "h3step": arm_h3step, "floor14": arm_floor14,
     "h3sym": arm_h3sym, "spinorc11": arm_spinorc11,
     "se": lambda: arm_se(*sys.argv[2:])}[what]()
