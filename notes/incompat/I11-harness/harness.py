"""Re-measure I10 and I11 (strain response and C_ijkl at nspin = 2 and as a spinor).

One arm per call, each saved to ``<out>/<arm>.npz``, so every run is short and
the comparison is a separate call. Run from the worktree root under the
one-python wrapper:

    py1.sh notes/incompat/I11-harness/harness.py si one whole
    py1.sh notes/incompat/I11-harness/harness.py si spinor walk
    py1.sh notes/incompat/I11-harness/harness.py se jvp
    py1.sh notes/incompat/I11-harness/harness.py compare

Arms:
  si <regime> <route>   si-electrostriction.in; regime one | two | spinor |
                        spinor-halved (control: the spinor with its occupied
                        count halved, the Kramers doubling dropped) | two-guard
                        (control: master's old guard, which must refuse);
                        route whole (memory_mode='speed') | walk (memory mode,
                        k_batch=1).
  us <regime>, paw <regime>   si-us-nosym.in / si-paw-nosym.in, one | two,
                        whole-k (the route an augmented C_ijkl takes).
  se jvp | jvp0         Se with SOC: C_ijkl from one jvp of the spinor stress,
                        at soc_scale 1 and 0 (the control).
  se fd <o1,o2,...>     the self-consistent energy of the cell strained by
                        offset * 4e-3 along e_11 (offset -2..2), same sphere.
  o2 [<c1;c2> [on,off]]  triplet O2: drho against a central difference (h=3e-3)
                        with occupied_block on (mask=on) or off (control).
"""

import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
# The script's own directory is sys.path[0], not the worktree, and the package
# installed in the environment is the main checkout's.
sys.path.insert(0, str(ROOT))

import defuqumat  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
assert str(Path(defuqumat.__file__).resolve()).startswith(str(ROOT)), "not the worktree's"

import jax.numpy as jnp  # noqa: E402

from defuqumat.io.pwin import read_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.response import strain as strain_module  # noqa: E402
from defuqumat.response.efield import _streams  # noqa: E402
from defuqumat.response.elastic import _walk_lacks, elastic_constants  # noqa: E402
from defuqumat.response.electrostriction import refined_states  # noqa: E402
from defuqumat.response.strain import strain_response, strain_tangent  # noqa: E402
from defuqumat.scf import Calculation, run_scf  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

CASES = ROOT / "tests" / "data" / "qe"
PSEUDO = ROOT / "tests" / "data" / "pseudo"
OUT = Path(os.environ.get("I11_OUT", Path(__file__).resolve().parent / "out"))
OUT.mkdir(parents=True, exist_ok=True)

IDENTITY = {"tr2": float(os.environ.get("I11_TR2", "1e-24")), "threshold": 1.0e-12}
#: A tighter tr2 names its arms, so that a convergence reading is a separate file.
SUFFIX = "" if "I11_TR2" not in os.environ else f"-tr2{os.environ['I11_TR2']}"
UNPOLARIZED = {"nspin": 2, "tot_magnetization": 0.0,
               "starting_magnetization": {(1,): 0.0}}
ROUTES = {"whole": {"memory_mode": "speed"},
          "walk": {"memory_mode": "memory", "k_batch": 1}}


def inputs(case, **overrides):
    parsed = read_pw_input(CASES / f"{case}.in")
    parsed.namelists["system"].update(overrides)
    system = build_system(parsed)
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return system, pseudos


def converged(system, pseudos, route="whole"):
    calculation = Calculation(system, pseudos, **ROUTES[route])
    t0 = time.time()
    result = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-12,
                     max_iterations=200)
    print(f"scf: converged={result.converged} E={result.total_energy:.12f} "
          f"in {time.time() - t0:.1f} s", flush=True)
    assert result.converged
    return calculation, result


def response_and_constants(calculation, result, name, elastic=True):
    eigenvalues, psi = refined_states(calculation, result)
    walks = _streams(calculation, psi, False, what="the strain response")
    t0 = time.time()
    response = strain_response(calculation, psi, eigenvalues,
                               jnp.asarray(result.density), result.becsum,
                               walk=walks, **IDENTITY)
    print(f"{name}: strain response walked={walks} converged={response.converged} "
          f"iterations={len(response.history)} last |ddv|^2={response.history[-1]:.2e} "
          f"in {time.time() - t0:.1f} s", flush=True)
    assert response.converged
    out = {
        "drho": np.asarray([[np.asarray(response.drho[a, b]) for b in range(3)]
                            for a in range(3)]),
        "dvscf": np.asarray([[np.asarray(response.dvscf[a, b]) for b in range(3)]
                             for a in range(3)]),
        "deigenvalues": np.asarray(response.deigenvalues),
        "response_walked": walks,
    }
    if elastic:
        elastic_walks = _streams(calculation, psi, False, what="the elastic constants",
                                 whole_k=_walk_lacks(calculation))
        t0 = time.time()
        constants = elastic_constants(calculation, psi, eigenvalues, result.density,
                                      response)
        print(f"{name}: elastic walked={elastic_walks} in {time.time() - t0:.1f} s; "
              f"C11 = {constants.voigt[0, 0]:.11f} GPa", flush=True)
        out["tensor"] = constants.tensor
        out["voigt"] = constants.voigt
        out["elastic_walked"] = elastic_walks
    np.savez(OUT / f"{name}.npz", **out)
    return out


def arm_si(regime, route):
    name = f"si-{regime}-{route}"
    overrides = {"one": {}, "two": UNPOLARIZED, "spinor": {"noncolin": True},
                 "spinor-halved": {"noncolin": True}, "spinor-halfrho": {"noncolin": True},
                 "two-guard": UNPOLARIZED}[regime]
    system, pseudos = inputs("si-electrostriction", **overrides)
    calculation, result = converged(system, pseudos, route)
    if regime == "two-guard":
        # Master's guard, verbatim in effect: nspin != 1 refused.
        def old_guard(calc):
            if calc.nspin != 1 or calc.noncolin:
                raise NotImplementedError("old guard: nspin = 1 only")
        strain_module.require_a_measured_spin_regime = old_guard
        try:
            response_and_constants(calculation, result, name)
        except NotImplementedError as error:
            print(f"{name}: refused as master refuses: {error}", flush=True)
        return
    if regime == "spinor-halved":
        # The control: the spinor's occupied count at the nspin = 1 value, the
        # Kramers doubling dropped. A check that cannot tell this from the
        # identity proves nothing. (Measured: the solver's own guard refuses it,
        # since 4 of 8 spinor bands cut silicon's multiplets.)
        original = strain_module.occupied_counts

        def halved(calc):
            return tuple(int(c) // 2 for c in original(calc))
        strain_module.occupied_counts = halved
    if regime == "spinor-halfrho":
        # The control that returns a number: the lifted call itself, the spinor
        # branch of the strained density, with its occupations halved -- a
        # factor of two in the spin sum of the one term the lift added.
        original_density = strain_module._smooth_density

        def half(moved, states, weights):
            if moved.noncolin:
                return original_density(moved, states, 0.5 * weights)
            return original_density(moved, states, weights)
        strain_module._smooth_density = half
    response_and_constants(calculation, result, name)


def arm_augmented(case, regime, route="whole"):
    """An augmented cell; walked, the strain response alone (C_ijkl takes whole-k)."""
    name = f"{case}-{regime}-{route}{SUFFIX}"
    overrides = {"one": {}, "two": UNPOLARIZED}[regime]
    system, pseudos = inputs({"us": "si-us-nosym", "paw": "si-paw-nosym"}[case],
                             **overrides)
    calculation, result = converged(system, pseudos, route)
    response_and_constants(calculation, result, name, elastic=(route == "whole"))


def arm_ground_state(case):
    """The floor of the nspin = 2 identity in the ground state itself, no response.

    The two SCFs of one cell, at nspin = 1 and with two identical channels: the
    density summed over the channels, each channel's potential and becsum, and the
    total energy, so that a response identity at the same level is read as the
    ground state's floor rather than as a term.
    """
    file = {"si": "si-electrostriction", "us": "si-us-nosym", "paw": "si-paw-nosym"}[case]
    runs = {}
    for regime, overrides in (("one", {}), ("two", UNPOLARIZED)):
        system, pseudos = inputs(file, **overrides)
        calculation, result = converged(system, pseudos, "whole")
        potential = calculation.potential(jnp.asarray(result.density))
        runs[regime] = (result, np.asarray(potential.v_scf))
    (one, v_one), (two, v_two) = runs["one"], runs["two"]
    rho_one, rho_two = np.asarray(one.density), np.asarray(two.density)
    print(f"gs {case}: E {one.total_energy:.14f} against {two.total_energy:.14f}, "
          f"difference {abs(one.total_energy - two.total_energy):.2e} Ry", flush=True)
    print(f"gs {case}: density (sum of channels) {relative(rho_two.sum(axis=0), rho_one[0]):.2e}",
          flush=True)
    for spin in range(2):
        print(f"gs {case}: v_scf[{spin}] {relative(v_two[spin], v_one[0]):.2e}", flush=True)
    if one.becsum is not None and len(one.becsum):
        for a, (b_one, b_two) in enumerate(zip(one.becsum, two.becsum)):
            if b_one is None:
                continue
            b_one, b_two = np.asarray(b_one), np.asarray(b_two)
            print(f"gs {case}: becsum[{a}] summed {relative(b_two.sum(axis=0), b_one[0]):.2e} "
                  f"shapes {b_one.shape} {b_two.shape}", flush=True)


def arm_channels():
    """How equal the two channels of the identity cells are, against the magnet guard.

    ``elastic._require_a_measured_spin_state`` refuses a magnetization density
    above ``MAGNETIZATION_TOLERANCE`` of the density; the identity cells must pass.
    """
    from defuqumat.response.elastic import (
        MAGNETIZATION_TOLERANCE, _require_a_measured_spin_state)

    for case, file in (("si", "si-electrostriction"), ("us", "si-us-nosym"),
                       ("paw", "si-paw-nosym")):
        system, pseudos = inputs(file, **UNPOLARIZED)
        calculation, result = converged(system, pseudos, "whole")
        density = np.asarray(result.density)
        ratio = (np.abs(density[0] - density[1]).max()
                 / np.abs(density[0] + density[1]).max())
        _require_a_measured_spin_state(calculation, density)
        print(f"channels {case}: max|n_up - n_down| / max n = {ratio:.2e} "
              f"(guard at {MAGNETIZATION_TOLERANCE:.0e}), the guard passes", flush=True)


def arm_field(case):
    """The same identity for the field response, a quantity validated at nspin = 2 (P70).

    If the PAW strain identity's 1e-9 shows up here too, it belongs to the shared
    nspin = 2 one-centre response, not to the strain coordinate.
    """
    from defuqumat.response.efield import dielectric_tensor

    file = {"si": "si-electrostriction", "us": "si-us-nosym", "paw": "si-paw-nosym"}[case]
    runs = {}
    for regime, overrides in (("one", {}), ("two", UNPOLARIZED)):
        system, pseudos = inputs(file, **overrides)
        calculation, result = converged(system, pseudos, "whole")
        eigenvalues, psi = refined_states(calculation, result)
        t0 = time.time()
        tensor = dielectric_tensor(calculation, psi, eigenvalues,
                                   jnp.asarray(result.density), result.becsum,
                                   tr2=1e-24, threshold=1e-12, born_charges=False)
        print(f"field {case} {regime}: epsilon_xx {tensor.epsilon[0, 0]:.14f} "
              f"in {time.time() - t0:.1f} s", flush=True)
        runs[regime] = tensor
    one, two = runs["one"], runs["two"]
    print(f"field {case}: epsilon {relative(two.epsilon, one.epsilon):.2e}", flush=True)
    induced_one = np.asarray(one.induced_density)
    induced_two = np.asarray(two.induced_density)
    print(f"field {case}: induced density (sum of channels) "
          f"{relative(induced_two.sum(axis=1), induced_one[:, 0]):.2e}", flush=True)


def arm_se(kind, offset=None):
    system, pseudos = inputs("se-trigonal-soc")
    if kind == "jvp0":
        system = system.with_soc_scale(0.0)
    calculation, result = converged(system, pseudos,
                                    "walk" if kind == "jvpwalk" else "whole")
    if kind in ("jvp", "jvp0", "jvpwalk"):
        out = response_and_constants(calculation, result, f"se-{kind}")
        print(f"se-{kind}: C_1111 C_1212 C_3333 (Ry/bohr^3) = "
              f"{out['tensor'][0, 0, 0, 0]:.10e} {out['tensor'][0, 1, 0, 1]:.10e} "
              f"{out['tensor'][2, 2, 2, 2]:.10e}", flush=True)
        whole = OUT / "se-jvp.npz"
        if kind == "jvpwalk" and whole.exists():
            reference = np.load(whole)
            print(f"se walked against whole-k: C_ijkl "
                  f"{relative(out['tensor'], reference['tensor']):.2e}, drho "
                  f"{relative(out['drho'], reference['drho']):.2e}, deig "
                  f"{relative(out['deigenvalues'], reference['deigenvalues']):.2e}",
                  flush=True)
        return
    step = 4e-3
    # ``offset`` is one integer or a comma list, all from the one base SCF.
    for offset in (int(o) for o in str(offset).split(",")):
        energy = result.total_energy
        if offset != 0:
            moved = Calculation(system, pseudos, **ROUTES["whole"]).at_strain(
                offset * step * strain_tangent(0, 0))
            t0 = time.time()
            again = run_scf(system, pseudos, calculation=moved, conv_thr=1e-12,
                            max_iterations=200, starting_density=result.density,
                            starting_wavefunctions=result.wavefunctions)
            assert again.converged
            energy = again.total_energy
            print(f"se fd {offset}: E = {energy:.14f} in {time.time() - t0:.1f} s",
                  flush=True)
        np.savez(OUT / f"se-fd{offset:+d}.npz", energy=energy,
                 volume=calculation.system.cell.volume, step=step)


def arm_o2_walk(component="0,2"):
    """The walked strain response of O2 (chunked_strain's own occupied_block call).

    One k-point, so memory mode would not walk; ``walk=True`` asks for the walked
    route by hand. Mask on and off on the walked route, both against the central
    difference, and the walked answer against the whole-k one.
    """
    from defuqumat.response import chunked_strain

    original_block = strain_module.occupied_block
    system, pseudos = inputs("o2-fixed-lsda", nosym=True, noinv=True)
    calculation, result = converged(system, pseudos, "whole")
    eigenvalues, psi = refined_states(calculation, result)
    component = tuple(int(c) for c in component.split(","))
    responses = {}
    for label, walk, mask in (("whole-on", False, "on"), ("walk-on", True, "on"),
                              ("walk-off", True, "off")):
        block = original_block if mask == "on" else (lambda overlap, projector_mask: overlap)
        strain_module.occupied_block = block
        chunked_strain.occupied_block = block
        t0 = time.time()
        response = strain_response(calculation, psi, eigenvalues,
                                   jnp.asarray(result.density), result.becsum,
                                   walk=walk, **IDENTITY)
        print(f"o2 {label}: converged={response.converged} in {time.time() - t0:.1f} s",
              flush=True)
        assert response.converged
        responses[label] = np.asarray(response.drho[component])
    strain_module.occupied_block = chunked_strain.occupied_block = original_block
    print(f"o2 {component} walked against whole-k (mask on): "
          f"{relative(responses['walk-on'], responses['whole-on']):.2e}", flush=True)
    step = 3e-3
    tangent = strain_tangent(*component)
    densities = []
    for sign in (1, -1):
        moved = Calculation(system, pseudos, **ROUTES["whole"]).at_strain(sign * step * tangent)
        again = run_scf(system, pseudos, calculation=moved, conv_thr=1e-12,
                        max_iterations=200, starting_density=result.density,
                        starting_wavefunctions=result.wavefunctions)
        assert again.converged
        densities.append(np.asarray(again.density))
    difference = (densities[0] - densities[1]) / (2 * step)
    for label, ours in responses.items():
        for spin in range(2):
            rel = (np.abs(ours[spin] - difference[spin]).max()
                   / np.abs(difference[spin]).max())
            print(f"o2 {component} {label} spin {spin}: {rel:.3e}", flush=True)


def arm_o2(components="0,2;2,2", masks="on,off"):
    """drho of triplet O2 against a central difference, per component and mask.

    One base SCF and one pair of strained SCFs per component; the response is
    solved once per mask (``off`` is the control: :func:`occupied_block` made the
    identity, the 2026-10-16 code). The reference does not depend on the mask.
    """
    original_block = strain_module.occupied_block
    system, pseudos = inputs("o2-fixed-lsda", nosym=True, noinv=True)
    calculation, result = converged(system, pseudos, "whole")
    eigenvalues, psi = refined_states(calculation, result)
    responses = {}
    for mask in masks.split(","):
        strain_module.occupied_block = (
            original_block if mask == "on" else
            (lambda overlap, projector_mask: overlap))
        t0 = time.time()
        response = strain_response(calculation, psi, eigenvalues,
                                   jnp.asarray(result.density), result.becsum,
                                   walk=False, **IDENTITY)
        print(f"o2 mask={mask}: response converged={response.converged} "
              f"in {time.time() - t0:.1f} s", flush=True)
        assert response.converged
        responses[mask] = response
    strain_module.occupied_block = original_block
    step = 3e-3
    for component in components.split(";"):
        component = tuple(int(c) for c in component.split(","))
        tangent = strain_tangent(*component)
        densities = []
        for sign in (1, -1):
            moved = Calculation(system, pseudos, **ROUTES["whole"]).at_strain(
                sign * step * tangent)
            again = run_scf(system, pseudos, calculation=moved, conv_thr=1e-12,
                            max_iterations=200, starting_density=result.density,
                            starting_wavefunctions=result.wavefunctions)
            assert again.converged
            densities.append(np.asarray(again.density))
        difference = (densities[0] - densities[1]) / (2 * step)
        for mask, response in responses.items():
            ours = np.asarray(response.drho[component])
            for spin in range(2):
                rel = (np.abs(ours[spin] - difference[spin]).max()
                       / np.abs(difference[spin]).max())
                print(f"o2 {component} mask={mask} spin {spin}: {rel:.3e}", flush=True)


def relative(ours, reference):
    ours, reference = np.asarray(ours), np.asarray(reference)
    return float(np.abs(ours - reference).max() / np.abs(reference).max())


def compare():
    def load(name):
        path = OUT / f"{name}.npz"
        return np.load(path) if path.exists() else None

    for route in ("whole", "walk"):
        one = load(f"si-one-{route}")
        if one is None:
            continue
        for regime in ("two", "spinor", "spinor-halved", "spinor-halfrho"):
            arm = load(f"si-{regime}-{route}")
            if arm is None:
                continue
            print(f"-- si {regime} against nspin = 1, route {route} "
                  f"(response walked {bool(arm['response_walked'])}, "
                  f"elastic walked {bool(arm['elastic_walked'])})")
            if regime == "two":
                print(f"   drho (sum of channels) {relative(arm['drho'].sum(axis=2), one['drho'][:, :, 0]):.2e}")
                print(f"   drho (one channel)     {relative(arm['drho'][:, :, 0], one['drho'][:, :, 0]):.2e}")
                for spin in range(2):
                    print(f"   dvscf[{spin}] {relative(arm['dvscf'][:, :, spin], one['dvscf'][:, :, 0]):.2e}"
                          f"  deig[{spin}] {relative(arm['deigenvalues'][:, :, spin], one['deigenvalues'][:, :, 0]):.2e}")
            else:
                print(f"   drho  {relative(arm['drho'][:, :, 0], one['drho'][:, :, 0]):.2e}")
                print(f"   dvscf {relative(arm['dvscf'][:, :, 0], one['dvscf'][:, :, 0]):.2e}")
                deig = np.sort(arm["deigenvalues"][:, :, 0], axis=-1)
                doubled = np.sort(np.repeat(one["deigenvalues"][:, :, 0], 2, axis=-1), axis=-1)
                if deig.shape == doubled.shape:
                    print(f"   deig (Kramers doubled) {relative(deig, doubled):.2e}")
                else:
                    print(f"   deig shapes differ: {deig.shape} against {doubled.shape}")
            print(f"   C_ijkl {relative(arm['tensor'], one['tensor']):.2e}  "
                  f"C11 {arm['voigt'][0, 0]:.11f} against {one['voigt'][0, 0]:.11f} GPa")
    for regime in ("one", "two", "spinor"):
        whole, walk = load(f"si-{regime}-whole"), load(f"si-{regime}-walk")
        if whole is None or walk is None:
            continue
        print(f"-- si {regime}: walked against whole-k: drho "
              f"{relative(walk['drho'], whole['drho']):.2e}, deig "
              f"{relative(walk['deigenvalues'], whole['deigenvalues']):.2e}, C_ijkl "
              f"{relative(walk['tensor'], whole['tensor']):.2e}")
    for case in ("us", "paw"):
        one, two = load(f"{case}-one-whole"), load(f"{case}-two-whole")
        if one is None or two is None:
            continue
        print(f"-- {case} nspin = 2 against nspin = 1 (whole-k): drho "
              f"{relative(two['drho'].sum(axis=2), one['drho'][:, :, 0]):.2e}, dvscf "
              f"{max(relative(two['dvscf'][:, :, s], one['dvscf'][:, :, 0]) for s in range(2)):.2e}, deig "
              f"{max(relative(two['deigenvalues'][:, :, s], one['deigenvalues'][:, :, 0]) for s in range(2)):.2e}, C_ijkl "
              f"{relative(two['tensor'], one['tensor']):.2e} (C11 {two['voigt'][0, 0]:.11f} "
              f"against {one['voigt'][0, 0]:.11f})")
        tight_one, tight_two = load(f"{case}-one-whole{SUFFIX}"), load(f"{case}-two-whole{SUFFIX}")
        if SUFFIX and tight_one is not None and tight_two is not None:
            print(f"-- {case} at {SUFFIX[1:]}: nspin = 2 against nspin = 1: drho "
                  f"{relative(tight_two['drho'].sum(axis=2), tight_one['drho'][:, :, 0]):.2e}, dvscf "
                  f"{max(relative(tight_two['dvscf'][:, :, s], tight_one['dvscf'][:, :, 0]) for s in range(2)):.2e}, C_ijkl "
                  f"{relative(tight_two['tensor'], tight_one['tensor']):.2e}; nspin = 1 against "
                  f"tr2 = 1e-24: dvscf {relative(tight_one['dvscf'], one['dvscf']):.2e}, "
                  f"nspin = 2: dvscf {relative(tight_two['dvscf'], two['dvscf']):.2e}")
        walked = load(f"{case}-two-walk")
        if walked is not None:
            print(f"-- {case} nspin = 2, walked against whole-k: drho "
                  f"{relative(walked['drho'], two['drho']):.2e}, dvscf "
                  f"{relative(walked['dvscf'], two['dvscf']):.2e}, deig "
                  f"{relative(walked['deigenvalues'], two['deigenvalues']):.2e}")
    energies = {o: load(f"se-fd{o:+d}") for o in (-2, -1, 0, 1, 2)}
    jvp = load("se-jvp")
    if jvp is not None and all(v is not None for v in energies.values()):
        e = {o: float(v["energy"]) for o, v in energies.items()}
        step, volume = float(energies[0]["step"]), float(energies[0]["volume"])
        second = (-e[2] + 16 * e[1] - 30 * e[0] + 16 * e[-1] - e[-2]) / (12 * step**2)
        reference = second / volume
        ours = float(jvp["tensor"][0, 0, 0, 0])
        print(f"-- se C_1111: jvp {ours:.10e}, five-point {reference:.10e}, "
              f"relative {abs(ours - reference) / abs(reference):.2e}")
        nosoc = load("se-jvp0")
        if nosoc is not None:
            other = float(nosoc["tensor"][0, 0, 0, 0])
            print(f"-- se C_1111 at soc_scale 0: {other:.10e}, moved by "
                  f"{abs(other - ours) / abs(ours):.2e} relative from soc_scale 1")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "si":
        arm_si(sys.argv[2], sys.argv[3])
    elif what in ("us", "paw"):
        arm_augmented(what, *sys.argv[2:])
    elif what == "se":
        arm_se(*sys.argv[2:])
    elif what == "o2walk":
        arm_o2_walk(*sys.argv[2:])
    elif what == "o2":
        arm_o2(*sys.argv[2:])
    elif what == "channels":
        arm_channels()
    elif what == "field":
        arm_field(sys.argv[2])
    elif what == "gs":
        arm_ground_state(sys.argv[2])
    elif what == "compare":
        compare()
