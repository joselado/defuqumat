"""The spin-orbit checks of P202: each third derivative against a finite difference.

One arm per call, each saved to ``<out>/<cell>-<arm>.npz``, so an arm fits one
slot and the comparison is a separate call. ``<cell>`` is ``se``
(``se-trigonal-soc.in``, norm-conserving, ``lspinorb``) or ``alas``
(``alas-epsilon-us-soc.in``'s fully relativistic ultrasoft pair on an unshifted
``2 2 2`` with ``nosym``, at ``ecutwfc = 20``, ``ecutrho = 160``); ``sewedge``
and ``alaswedge`` are the same cells with the point group on.

    soc.py <cell> ground             the unmoved cell: SCF, eps, and the refined
                                     states, the field's b and the density saved
                                     (the piezo difference and the moved SCFs
                                     read them). Runs on master's code.
    soc.py <cell> base [soc0]        the analytic tensors named in S3_QUANTITIES
                                     at the unmoved cell. ``soc0`` runs the same
                                     at soc_scale = 0 (the control).
    soc.py <cell> strain a b h       eps and the occupied projector's contraction
                                     with the saved b at strain +h and -h along
                                     strain_tangent(a, b), same sphere.
    soc.py <cell> disp atom cart h   eps at the atom displaced by +h and -h (bohr).
    soc.py <cell> compare            every difference against its analytic number.

``S3_MUTATE`` breaks one spinor term for the ``base`` arm, as a control, and
tags the output ``-mut-<name>``:

    becsum     the ``becsum`` inside the second-order energy built at
               ``soc_scale = 0`` (``fcoef`` dropped: the j-averaged occupations),
               which the identity without spin-orbit coupling cannot see;
    sandwich   ``piezo.constraint_strain_term`` with ``1 x qq`` for ``qq_so``
               (I3's mutation in the strain coordinate). The walked
               differentiated route has its own copy of the sandwich
               (``born.constraint_sandwich_at``), so it does not move.

Environment: ``S3_OUT`` (output directory), ``S3_QUANTITIES`` (a comma list out
of raman, es, piezo, piezoz, piezos, born; default all that the cell runs),
``S3_ROUTE`` (whole or walk, default whole).
"""
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

from common import (IDENTITY, ROUTES, converged, es, inputs, nl, pz, relative)

import jax.numpy as jnp  # noqa: E402

from defuqumat.response.efield import dielectric_tensor  # noqa: E402
from defuqumat.response.electrostriction import refined_states  # noqa: E402
from defuqumat.response.strain import strain_response, strain_tangent  # noqa: E402

OUT = Path(os.environ.get("S3_OUT", Path(__file__).resolve().parent / "out"))
OUT.mkdir(parents=True, exist_ok=True)
ROUTE = os.environ.get("S3_ROUTE", "whole")
CONV = float(os.environ.get("S3_CONV", "1e-13"))
warnings.simplefilter("ignore")

CELLS = {
    "se": dict(case="se-trigonal-soc"),
    # The same cell with its point group on: the symmetry-reduced k-set, whose
    # tensors the rank-3 and rank-4 averages complete.
    "sewedge": dict(case="se-trigonal-soc", wedge=True),
    "alas": dict(case="alas-epsilon-us-soc", kmesh=2, ecutwfc=20.0, ecutrho=160.0),
    "alaswedge": dict(case="alas-epsilon-us-soc", kmesh=2, ecutwfc=20.0,
                      ecutrho=160.0, wedge=True),
}


MUTATE = os.environ.get("S3_MUTATE", "")


def mutate():
    if MUTATE == "becsum":
        from defuqumat.pseudo.spinorbit import becsum_transform
        from defuqumat.scf.density import spinor_becsum

        strain_module = __import__("importlib").import_module(
            "defuqumat.response.strain")

        def averaged(moved, states, weights):
            if not moved.is_ultrasoft:
                return ()
            blocks = spinor_becsum(
                states[0], moved.projectors, weights[0], moved.species_channels,
                moved.k_batch, spiral=moved.spiral)
            return tuple(
                None if block is None else becsum_transform(
                    jnp.asarray(moved.spin_orbit[t].fcoef).astype(block.dtype),
                    block, moved.nspin_mag, soc_scale=0.0)
                for t, block in enumerate(blocks))

        strain_module.mixed_becsum = averaged
        es.mixed_becsum = averaged
    elif MUTATE == "sandwich":
        from defuqumat.batching import map_k
        from defuqumat.eager import compiled_jvp

        def scalar_sandwich(calculation, solver, weights, commutator):
            occupied, nocc, batch = solver.psi, solver.nocc, calculation.k_batch

            def sandwich(strain_):
                moved = calculation.at_strain(strain_)
                vkb = moved.projectors.vkb
                npwx = vkb.shape[1]
                qq = jnp.asarray(moved.projectors.qq).astype(vkb.dtype)

                def one_k(ik):
                    shape = occupied[0][ik].shape[:-1] + (2, npwx)
                    left = jnp.einsum("gc,nag->nac", vkb[ik].conj(),
                                      occupied[0][ik].reshape(shape))
                    right = jnp.einsum("gc,nag->nac", vkb[ik].conj(),
                                       commutator[0][ik].reshape(shape))
                    return jnp.einsum("nai,ij,naj->n", left.conj(), qq, right)

                values = map_k(one_k, jnp.arange(occupied.shape[1]), batch=batch)
                return jnp.sum(weights[0][:, :nocc] * values)

            out = np.zeros((3, 3), dtype=complex)
            for a in range(3):
                for b in range(a, 3):
                    _, derivative = compiled_jvp(
                        sandwich, (jnp.zeros((3, 3)),), (strain_tangent(a, b),))
                    out[a, b] = out[b, a] = complex(derivative)
            return out

        pz.constraint_strain_term = scalar_sandwich
    elif MUTATE:
        raise SystemExit(f"unknown S3_MUTATE {MUTATE!r}")


def system_of(cell, soc=True):
    system, pseudos = inputs(**CELLS[cell])
    if not soc:
        system = system.with_soc_scale(0.0)
    return system, pseudos


def epsilon_of(calculation, result, keep=False):
    """``eps`` (``dielec.f90``'s sum, ``nosym`` so no average), and the field's stores."""
    eigenvalues, psi = refined_states(calculation, result)
    field = dielectric_tensor(
        calculation, psi, eigenvalues, jnp.asarray(result.density), result.becsum,
        born_charges=False, keep_internals=True, **IDENTITY)
    assert field.converged
    return np.asarray(field.epsilon), field, eigenvalues, psi


def ground(cell):
    tag = f"{cell}-ground"
    system, pseudos = system_of(cell)
    started = time.time()
    calculation, result = converged(system, pseudos, ROUTE, conv_thr=CONV)
    print(f"{tag}: SCF E = {float(result.total_energy):.12f} Ry in "
          f"{time.time() - started:.0f} s", flush=True)
    epsilon, field, _, _ = epsilon_of(calculation, result)
    solver = field.internals["solver"]
    print(f"{tag}: eps diag {np.diag(epsilon)} in {time.time() - started:.0f} s",
          flush=True)
    np.savez(OUT / f"{tag}.npz", epsilon=epsilon, psi=np.asarray(solver.psi),
             weights=np.asarray(solver.weights),
             bare=np.asarray(jnp.stack(field.internals["bare"])),
             density=np.asarray(result.density),
             volume=float(calculation.system.cell.volume))


def base(cell, soc=True):
    wanted = os.environ.get("S3_QUANTITIES", "raman,es,piezo,piezoz,piezos,born")
    tag = (f"{cell}-base" + ("" if soc else "-soc0")
           + (f"-mut-{MUTATE}" if MUTATE else "")
           + "-" + wanted.replace(",", "+"))
    mutate()
    system, pseudos = system_of(cell, soc)
    started = time.time()
    seed = OUT / f"{cell}-ground.npz"
    options = ({"starting_density": jnp.asarray(np.load(seed)["density"])}
               if soc and seed.exists() else {})
    calculation, result = converged(system, pseudos, ROUTE, conv_thr=CONV,
                                    **options)
    print(f"{tag}: SCF E = {float(result.total_energy):.12f} Ry in "
          f"{time.time() - started:.0f} s", flush=True)
    wanted = [q for q in wanted.split(",") if q]
    out = {}
    epsilon, field, eigenvalues, psi = epsilon_of(calculation, result)
    out["epsilon"] = epsilon
    solver = field.internals["solver"]
    out["volume"] = float(calculation.system.cell.volume)
    print(f"{tag}: eps diag {np.diag(epsilon)}", flush=True)
    np.savez(OUT / f"{tag}.npz", **out)
    for quantity in wanted:
        started = time.time()
        try:
            if quantity == "raman":
                value = nl.raman_tensors(calculation, result, **IDENTITY).raman
            elif quantity == "es":
                value = es.electrostriction(
                    calculation, result, elastic=False, **IDENTITY).depsilon_dstrain
            elif quantity in ("piezo", "piezoz"):
                method = "zstar_eu" if quantity == "piezoz" else "autodiff"
                value = pz.piezoelectric_tensor(
                    calculation, result, kmesh_warning=False, method=method,
                    **IDENTITY).e
            elif quantity == "piezos":
                # The interchanged contraction: the strain's response against
                # the field's bare perturbation.
                response = strain_response(
                    calculation, psi, eigenvalues, jnp.asarray(result.density),
                    result.becsum, walk=False, **IDENTITY)
                assert response.converged
                value = pz.piezoelectric_from_strain_response(
                    calculation, solver, field.internals["bare"], response)
            elif quantity == "born":
                from defuqumat.response.born import born_effective_charges  # noqa: F401
                charged = dielectric_tensor(
                    calculation, psi, eigenvalues, jnp.asarray(result.density),
                    result.becsum, born_charges=True, **IDENTITY)
                out["born"] = np.asarray(charged.born_charges)
                value = pz.born_charges_from_stress_route(
                    calculation, psi, eigenvalues,
                    jnp.asarray(field.internals["weights"]),
                    jnp.asarray(result.density), result.becsum,
                    field.internals["dpsi"], solver.nocc)
                quantity = "born_stress_route"
        except Exception as error:  # noqa: BLE001
            print(f"{tag}: {quantity} FAILED {type(error).__name__}: "
                  f"{str(error)[:300]}", flush=True)
            continue
        out[quantity] = np.asarray(value)
        print(f"{tag}: {quantity} max = {np.abs(out[quantity]).max():.10e} in "
              f"{time.time() - started:.0f} s", flush=True)
        np.savez(OUT / f"{tag}.npz", **out)


def projector_contraction(reference, psi_moved):
    """``sum_kn w Re <b_a,kn| P_occ(moved) |psi_kn>`` for the three field directions.

    Gauge invariant: ``P_occ`` is the projector on the moved cell's occupied
    states, on the same integer sphere, and the sum over ``n`` is a trace over
    the unmoved occupied set, whose ``b`` turns with it.
    """
    psi, bare, weights = reference["psi"], reference["bare"], reference["weights"]
    # ``P_c b``: a few hundred CG steps leave ``<psi|b>`` at 1e-6 of ``|b|``,
    # and the difference below is first order in it.
    bare = bare - np.einsum("skmg,askmn->askng", psi,
                            np.einsum("skmg,askng->askmn", psi.conj(), bare))
    moved = np.asarray(psi_moved)[:, :, :psi.shape[2]]
    left = np.einsum("askng,skmg->askmn", bare.conj(), moved)     # <b_n|psi_m(h)>
    right = np.einsum("skmg,skng->skmn", moved.conj(), psi)       # <psi_m(h)|psi_n>
    return np.einsum("skn,askmn,skmn->a", weights, left, right).real


def moved_pair(cell, mover, tag, step):
    system, pseudos = system_of(cell)
    reference = dict(np.load(OUT / f"{cell}-ground.npz"))
    out = {"step": step}
    for sign in (+1, -1):
        started = time.time()
        calculation, result = converged(
            system, pseudos, ROUTE, conv_thr=CONV,
            moved=lambda fresh, sign=sign: mover(fresh, sign * step),
            starting_density=jnp.asarray(reference["density"]))
        epsilon, field, _, psi = epsilon_of(calculation, result)
        name = "plus" if sign > 0 else "minus"
        out[f"epsilon_{name}"] = epsilon
        out[f"projector_{name}"] = projector_contraction(reference, psi)
        out[f"volume_{name}"] = float(calculation.system.cell.volume)
        print(f"{tag} {name}: E = {float(result.total_energy):.12f}, "
              f"eps diag {np.diag(epsilon)} in {time.time() - started:.0f} s",
              flush=True)
    np.savez(OUT / f"{tag}.npz", **out)


def strain(cell, a, b, step):
    tangent = strain_tangent(a, b)
    moved_pair(cell, lambda fresh, h: fresh.at_strain(h * tangent),
               f"{cell}-strain-{a}{b}-{step:g}", step)


def displacement(cell, atom, cart, step):
    def mover(fresh, h):
        positions = np.asarray(fresh.system.structure.positions).copy()
        positions[atom, cart] += h
        return fresh.at_positions(jnp.asarray(positions))

    moved_pair(cell, mover, f"{cell}-disp-{atom}{cart}-{step:g}", step)


def richardson(values):
    """``(4 D(h/2) - D(h)) / 3`` from ``{h: D(h)}`` with two steps, ``h`` and ``h/2``."""
    small, large = sorted(values)
    assert abs(large / small - 2.0) < 1e-9, (small, large)
    return (4.0 * values[small] - values[large]) / 3.0


def compare(cell):
    reference, control, mutants = {}, {}, {}
    for path in sorted(OUT.glob(f"{cell}-base-*.npz")):
        if "-mut-" in path.name:
            name = path.name.split("-mut-")[1].split("-")[0]
            mutants.setdefault(name, {}).update(dict(np.load(path)))
            continue
        target = control if "-soc0-" in path.name else reference
        target.update(dict(np.load(path)))
    for name, mutant in mutants.items():
        for key in sorted(set(mutant) & set(reference)):
            if key not in ("volume", "epsilon"):
                print(f"MUTANT {name}: {key} moves by "
                      f"{relative(mutant[key], reference[key]):.3e}")
        if "piezo" in mutant and "piezoz" in mutant:
            print(f"MUTANT {name}: piezo against piezoz "
                  f"{relative(mutant['piezo'], mutant['piezoz']):.3e}")
    volume = float(np.load(OUT / f"{cell}-ground.npz")["volume"])
    groups = {}
    for path in sorted(OUT.glob(f"{cell}-strain-*.npz")) + sorted(
            OUT.glob(f"{cell}-disp-*.npz")):
        kind, index, step = path.stem.split("-")[1:4]
        groups.setdefault((kind, index), {})[float(step)] = dict(np.load(path))
    for (kind, index), runs in groups.items():
        deps = {h: (r["epsilon_plus"] - r["epsilon_minus"]) / (2 * h)
                for h, r in runs.items()}
        steps = sorted(deps)
        if kind == "strain":
            a, b = int(index[0]), int(index[1])
            ours = reference.get("es")
            ours = None if ours is None else ours[:, :, a, b]
            other = control.get("es")
            other = None if other is None else other[:, :, a, b]
            name = f"d(eps)/dx_{a}{b}"
        else:
            atom, cart = int(index[0]), int(index[1])
            ours = reference.get("raman")
            ours = None if ours is None else ours[atom, cart]
            other = control.get("raman")
            other = None if other is None else other[atom, cart]
            name = f"d(eps)/dtau_{atom}{cart}"
        report(name, ours, other, deps, steps)
        if kind != "strain":
            continue
        # The piezoelectric column: -(2/Omega) d/dh sum w Re <b|P_occ(h)|psi>.
        dproj = {h: -2.0 * (r["projector_plus"] - r["projector_minus"]) / (2 * h)
                 / volume for h, r in runs.items()}
        for route in ("piezo", "piezoz", "piezos"):
            ours = reference.get(route)
            other = control.get(route)
            report(f"e_k{a}{b} ({route})",
                   None if ours is None else ours[:, a, b],
                   None if other is None else other[:, a, b], dproj, steps)
    for first, second in (("piezo", "piezoz"), ("piezo", "piezos")):
        if first in reference and second in reference:
            print(f"{first} against {second}: "
                  f"{relative(reference[first], reference[second]):.3e} "
                  f"(max {np.abs(reference[first]).max():.6e} e/bohr^2)")
    if "born" in reference and "born_stress_route" in reference:
        # ``Z* = Z_valence - electronic`` for a norm-conserving dataset, so the
        # anchor is the two arrays' sum being a multiple of the identity.
        total = reference["born"] + reference["born_stress_route"]
        trace = np.trace(total, axis1=1, axis2=2) / 3
        off = total - np.einsum("a,ij->aij", trace, np.eye(3))
        print(f"born: Z* + (the stress route's electronic half), trace/3 {trace}, "
              f"largest departure from Z_valence * 1: {np.abs(off).max():.3e}")
    wedge = {}
    for path in sorted(OUT.glob(f"{cell}wedge-base-*.npz")):
        wedge.update(dict(np.load(path)))
    for name in sorted(set(wedge) & set(reference)):
        if name != "volume":
            print(f"{name}: the wedge against the closed grid "
                  f"{relative(wedge[name], reference[name]):.3e}")
    if "epsilon" in reference and "epsilon" in control:
        print("epsilon: soc_scale=0 differs by "
              f"{relative(control['epsilon'], reference['epsilon']):.3e}")


def report(name, ours, other, differences, steps):
    if ours is None:
        print(f"{name}: no analytic value saved")
        return
    scale = np.abs(ours).max()
    line = f"{name}: analytic max {scale:.8e};"
    for h in steps:
        line += f" FD(h={h:g}) {np.abs(ours - differences[h]).max() / scale:.2e};"
    if len(steps) == 2:
        line += (f" Richardson "
                 f"{np.abs(ours - richardson(differences)).max() / scale:.2e};")
    if other is not None:
        line += f" soc_scale=0 analytic differs by {np.abs(ours - other).max() / scale:.2e}"
    print(line)


if __name__ == "__main__":
    cell, arm = sys.argv[1], sys.argv[2]
    print(f"route {ROUTE} ({ROUTES[ROUTE]}), conv_thr {CONV:g}", flush=True)
    if arm == "ground":
        ground(cell)
    elif arm == "base":
        base(cell, soc="soc0" not in sys.argv[3:])
    elif arm == "strain":
        strain(cell, int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]))
    elif arm == "disp":
        displacement(cell, int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]))
    elif arm == "compare":
        compare(cell)
    else:
        raise SystemExit(f"unknown arm {arm!r}")
