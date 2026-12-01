"""The acceptance numbers of plans/bands-robustness.md, on the package's own solver.

The 1H-NbSe2 monolayer of notes/bands-buffer/exit-probe (3 atoms, SG15, 18 A of vacuum,
SCF on 3x3x1 at conv_thr 1e-10, nbnd 24), with no prototype copy of the solver.

    python acceptance.py <outdir> dense 40   # SCF, dense eigh at Gamma and K, every arm
    python acceptance.py <outdir> path 25    # the 4 probe points: steps with and without the buffer
    python acceptance.py <outdir> path 60    # the 12-point path: mean steps with the buffer

Each arm is a call of the workflow (nscf.fixed_density_solve, or Calculator.get_bands),
so the clamp, the slice, the exit check and the second pass are the ones a user gets.
The SCF density and the dense reference are cached in <outdir>. About 3 min a run under
tools/local/py1.sh (4 GB).
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import scipy.linalg

import defuqumat
from defuqumat import Calculator
from defuqumat.scf.driver import _kpoints_rows
from defuqumat.solvers import davidson
from defuqumat.system.kpoints import KPoints
from defuqumat.workflows import nscf

print("defuqumat:", defuqumat.__file__, flush=True)
OUT = Path(sys.argv[1])
MODE = sys.argv[2] if len(sys.argv) > 2 else "dense"
ECUT = float(sys.argv[3]) if len(sys.argv) > 3 else 40.0
OUT.mkdir(parents=True, exist_ok=True)
PSEUDO = Path(defuqumat.__file__).parents[1] / "tests" / "data" / "pseudo"
NBND = 24
NREF = 48


def input_text(ecut):
    return f"""
 &control
    calculation = 'scf'
 /
 &system
    ibrav = 4, celldm(1) = 6.5044373210, celldm(3) = 5.2295177223,
    nat = 3, ntyp = 2, ecutwfc = {ecut},
    occupations = 'smearing', smearing = 'mv', degauss = 0.005, nbnd = {NBND},
 /
 &electrons
    conv_thr = 1.0d-10
 /
ATOMIC_SPECIES
 Nb  92.906  Nb.pbe-nc-sg15.UPF
 Se  78.971  Se.pbe-nc-sg15.UPF
ATOMIC_POSITIONS (crystal)
 Nb  0.0000000000  0.0000000000  0.0000000000
 Se  0.3333333333  0.6666666667  0.0933533333
 Se  0.3333333333  0.6666666667  -0.0933533333
K_POINTS {{automatic}}
 3 3 1 0 0 0
"""


def ground_state():
    """The calculator with its SCF; the SCF history is printed."""
    calc = Calculator.from_text(input_text(ECUT), PSEUDO, announce=False)
    t = time.time()
    scf = calc.get_scf()
    history = [(round(float(h.get("davidson_iterations", -1)), 2),
                int(h.get("davidson_unconverged", -1))) for h in scf.history]
    print(f"SCF at {ECUT:g} Ry: converged {scf.converged} in {scf.iterations} "
          f"iterations, {time.time() - t:.0f} s; (mean steps, unsettled) per "
          f"iteration {history}", flush=True)
    return calc, scf, history


def path(calc, rows=None):
    """G-M-K-G, 12 points (notes/bands-buffer/probe_top_bands.py); ``rows`` picks some."""
    verts = np.array([[0, 0, 0], [0.5, 0, 0], [1 / 3, 1 / 3, 0], [0, 0, 0]])
    kp = KPoints.band_path(verts, [4, 3, 4, 1], calc.system.cell, crystal=True)
    return kp if rows is None else _kpoints_rows(kp, np.asarray(rows))


def solve(calc, density, calculation, conv, buffer, check=True, second=True):
    saved = davidson.EXIT_RESIDUAL_ENERGY
    if not check:
        davidson.EXIT_RESIDUAL_ENERGY = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = time.time()
            solved = nscf.fixed_density_solve(
                calc.system, calc.pseudos, density, None, NBND, conv,
                calculation=calculation, keep_states=True, nbnd_buffer=buffer,
                second_pass=second)
            return solved, time.time() - t
    finally:
        davidson.EXIT_RESIDUAL_ENERGY = saved


def dense():
    calc, scf, history = ground_state()
    calculation = calc.calculation.at_kpoints(path(calc, [0, 7]))     # Gamma, K
    (ham,) = nscf.fixed_density_hamiltonians(calculation, scf.density)
    cache = OUT / f"exact-{ECUT:g}.npz"
    if cache.exists():
        data = np.load(cache)
        values, vectors = data["values"], data["vectors"]
    else:
        values, vectors = [], []
        for ik in range(ham.nk):
            t = time.time()
            m = np.asarray(ham.matrix(ik))
            live = np.flatnonzero(np.asarray(ham.state_mask[ik]))
            w, v = scipy.linalg.eigh(m[np.ix_(live, live)], subset_by_index=[0, NREF - 1])
            full = np.zeros((NREF, m.shape[0]), complex)
            full[:, live] = v.T
            values.append(w)
            vectors.append(full)
            del m
            print(f"dense k{ik}: npw {live.size}, {time.time() - t:.0f} s, "
                  f"e[18:28] = {np.round(w[18:28], 4)}", flush=True)
        values, vectors = np.array(values), np.array(vectors)
        np.savez(cache, values=values, vectors=vectors)

    def measure(solved):
        e = solved.eigenvalues[0]
        psi = np.asarray(solved.states[0])
        err = np.abs(e - values[:, :NBND]).max(axis=1)
        leak = []
        for ik in range(e.shape[0]):
            overlap = np.abs(vectors[ik].conj() @ psi[ik].T) ** 2          # (NREF, NBND)
            same = np.abs(values[ik][:, None] - values[ik][None, :NBND]) < 1e-6
            weight = (overlap * same).sum(axis=0)
            leak.append(float(np.sqrt(np.clip(1.0 - weight, 0, None)).max()))
        return dict(steps=solved.steps[0].tolist(), unsettled=solved.unsettled[0].tolist(),
                    error=err.tolist(), leak=leak, buffer=solved.nbnd_buffer,
                    residual=None if solved.residual is None else solved.residual[0].tolist(),
                    second_pass=None if solved.second_pass is None
                    else solved.second_pass[0].tolist())

    arms = [("today", 0, True, True), ("B 8 + check (the default when on)", 8, True, True),
            ("B 8, no check", 8, False, True), ("B 4 + check", 4, True, True),
            ("B 4, no check", 4, False, True), ("B 2, first pass only", 2, True, False),
            ("B 2 + second pass", 2, True, True)]
    record = dict(ecut=ECUT, scf_history=history, arms={})
    for conv in (1e-6, 1e-10):
        ethr = nscf.fixed_density_ethr(conv, calculation.nelec)
        print(f"--- conv_thr {conv:.0e}, ethr {ethr:.1e}; columns Gamma, K", flush=True)
        for name, buffer, check, second in arms:
            solved, seconds = solve(calc, scf.density, calculation, conv, buffer, check, second)
            row = measure(solved)
            row["seconds"] = seconds
            record["arms"][f"{name} | {conv:.0e}"] = row
            print(f"{name:36s} steps {row['steps']} unsettled {row['unsettled']} "
                  f"error {['%.0e' % x for x in row['error']]} leak "
                  f"{['%.0e' % x for x in row['leak']]} residual "
                  f"{None if row['residual'] is None else ['%.0e' % x for x in row['residual']]}"
                  f" second {row['second_pass']} {seconds:.0f} s", flush=True)
        # the second pass started from the first pass's states (warm) against fresh
        # vectors (cold, what the code does), on the B = 2 arm, at the solver
        record["warm_vs_cold" + f" | {conv:.0e}"] = warm_vs_cold(calculation, scf.density,
                                                                 ethr, values)
    # and through get_bands, the streamed route, for the result's fields
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bands = calc.get_bands(path(calc, [0, 7]), nbnd=NBND, conv_thr=1e-10, nbnd_buffer=8)
    record["get_bands_B8_1e-10"] = dict(
        iterations=np.asarray(bands.davidson_iterations).tolist(),
        unconverged=np.asarray(bands.davidson_unconverged).tolist(),
        edge_gap=np.asarray(bands.edge_gap).tolist(), converged=bands.converged,
        error=np.abs(bands.eigenvalues - values[:, :NBND]).max(axis=1).tolist())
    print("get_bands(nbnd_buffer=8), conv_thr 1e-10:", record["get_bands_B8_1e-10"], flush=True)
    (OUT / f"dense-{ECUT:g}.json").write_text(json.dumps(record, indent=1))


def warm_vs_cold(calculation, density, ethr, values):
    """The second pass of the B = 2 arm, from fresh vectors and from the first pass's states."""
    (ham,) = nscf.fixed_density_hamiltonians(calculation, density)
    bound = nscf.exit_residual_for(calculation, ethr, (ham,))
    first = davidson.davidson_eigensolver_all(ham, NBND + 2, None, ethr, return_steps=True,
                                              nbuffer=2, exit_residual=bound)
    out = dict(first_steps=np.asarray(first[2]).tolist(),
               first_unsettled=np.asarray(first[3]).tolist())
    bigger = 10
    cold = davidson.davidson_eigensolver_all(ham, NBND + bigger, None, ethr, return_steps=True,
                                             nbuffer=bigger, exit_residual=bound)
    import jax.numpy as jnp
    fresh = np.stack([np.asarray(davidson.starting_vectors(
        None, NBND + bigger, ham.ndim, ham.state_kinetic[ik], ham.state_mask[ik], ham.dtype))
        for ik in range(ham.nk)])
    fresh[:, :NBND] = np.asarray(first[1])
    warm = davidson.davidson_eigensolver_all(ham, NBND + bigger, jnp.asarray(fresh), ethr,
                                             return_steps=True, nbuffer=bigger,
                                             exit_residual=bound)
    for name, run in (("cold", cold), ("warm", warm)):
        out[name] = dict(steps=np.asarray(run[2]).tolist(),
                         unsettled=np.asarray(run[3]).tolist(),
                         error=np.abs(np.asarray(run[0]) - values[:, :NBND]).max(axis=1).tolist())
    print(f"second pass of B 2 at ethr {ethr:.0e}: {out}", flush=True)
    return out


def path_mode():
    calc, scf, history = ground_state()
    rows = [0, 2, 4, 7] if ECUT < 50 else None
    kp = path(calc, rows)
    record = dict(ecut=ECUT, scf_history=history, points=kp.nk, arms={})
    for conv in (1e-6, 1e-10):
        for buffer in ((0, 8) if ECUT < 50 else (8,)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t = time.time()
                bands = calc.get_bands(kp, nbnd=NBND, conv_thr=conv, nbnd_buffer=buffer)
            steps = np.asarray(bands.davidson_iterations)
            row = dict(steps=steps.tolist(),
                       unsettled=np.asarray(bands.davidson_unconverged).tolist(),
                       mean=float(steps.mean()), seconds=time.time() - t,
                       buffer=bands.nbnd_buffer)
            record["arms"][f"B {buffer} | {conv:.0e}"] = row
            print(f"conv_thr {conv:.0e} B {buffer}: steps {row['steps']} mean "
                  f"{row['mean']:.1f} unsettled {row['unsettled']} {row['seconds']:.0f} s",
                  flush=True)
    (OUT / f"path-{ECUT:g}.json").write_text(json.dumps(record, indent=1))


dense() if MODE == "dense" else path_mode()
