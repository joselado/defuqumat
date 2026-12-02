"""Second read of branch spinor-raman-walk: an independent route identity on a small cell.

route_probe2.py <worktree> <case> key=value ...
  ecut= ecutrho=    cutoffs (Ry)
  k="2 2 1"         unshifted mesh
  wedge=1           keep the file's symmetry (default nosym, noinv)
  noncolin=1        add noncolin to a scalar input
  kb=3              the walked arm's k_batch
  raman=1           Raman tensors and the matrix from the kept response too
  sprime=1          S' through the Hamiltonian's own apply_s against the mixed pass

One SCF in speed mode, then the Gamma dynamical matrix whole-k (speed) and walked
(memory mode, k_batch, host store), each arm asserting its route.
"""
import dataclasses
import re
import sys
import tempfile
import time
import types
import warnings
from pathlib import Path

import numpy as np

import jax
import jax.numpy as jnp

import defuqumat

print("defuqumat from", defuqumat.__file__, flush=True)

from defuqumat.io.pwin import read_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.response import chunked_phonon  # noqa: E402
from defuqumat.response.phonon import dynamical_matrix  # noqa: E402
from defuqumat.scf import Calculation, run_scf  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

root = Path(sys.argv[1])
case = sys.argv[2]
flags = dict(item.split("=", 1) for item in sys.argv[3:])
assert str(root) in defuqumat.__file__, "not the worktree's package"

text = (root / "tests/data/qe" / f"{case}.in").read_text()
if "k" in flags:
    text = re.sub(r"(K_POINTS[^\n]*\n)[^\n]*\n", rf"\g<1> {flags['k']} 0 0 0\n", text)
with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as handle:
    handle.write(text)
parsed = read_pw_input(handle.name)
Path(handle.name).unlink()
namelist = parsed.namelists["system"]
if flags.get("wedge") != "1":
    namelist.update({"nosym": True, "noinv": True})
else:
    namelist.update({"nosym": False, "noinv": False})
if "nbnd" in flags:
    namelist["nbnd"] = int(flags["nbnd"])
if flags.get("noncolin") == "1":
    namelist["noncolin"] = True
if "ecut" in flags:
    namelist["ecutwfc"] = float(flags["ecut"])
if "ecutrho" in flags:
    namelist["ecutrho"] = float(flags["ecutrho"])
if "occ" in flags:
    namelist.update({"occupations": "smearing", "degauss": float(flags["occ"])})
system = build_system(parsed)
pseudos = tuple(read_upf(root / "tests/data/pseudo" / s.pseudo_file)
                for s in system.structure.species)
kb = int(flags.get("kb", 3))
OPTIONS = ({} if flags.get("defaults") == "1"
           else {"tr2": 1.0e-24, "threshold": 1.0e-12})
print("options", OPTIONS, flush=True)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    whole_calc = Calculation(system, pseudos, memory_mode="speed")
    walk_calc = Calculation(system, pseudos, memory_mode="memory", k_batch=kb)
nk = system.kpoints.nk
print(f"{case}: nk = {nk}, noncolin = {whole_calc.noncolin}, nspin_mag = "
      f"{whole_calc.nspin_mag}, lspinorb = {getattr(system, 'lspinorb', None)}, "
      f"ultrasoft = {whole_calc.is_ultrasoft}, paw = {whole_calc.is_paw}, "
      f"symmetry = {whole_calc.use_symmetry}, k_batch = {kb}", flush=True)
assert whole_calc.noncolin and whole_calc.nspin_mag == 1 and nk > 1

start = time.time()
result = run_scf(system, pseudos, calculation=whole_calc, conv_thr=1e-12,
                 max_iterations=300)
assert result.converged
print(f"SCF {time.time() - start:.0f} s, psi {np.asarray(result.wavefunctions).shape}",
      flush=True)

calls = []
original = chunked_phonon.StreamedDisplacements.force_constants


def counted(self, *args, **keywords):
    calls.append(1)
    return original(self, *args, **keywords)


chunked_phonon.StreamedDisplacements.force_constants = counted


def relative(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


density = jnp.asarray(result.density)
hosted = np.asarray(result.wavefunctions)

if flags.get("matrix", "1") == "1":
    start = time.time()
    whole = dynamical_matrix(whole_calc, result.wavefunctions, result.eigenvalues,
                             density, result.becsum, **OPTIONS)
    assert not calls, "the whole arm walked"
    print(f"whole matrix {time.time() - start:.0f} s, converged {whole.converged}",
          flush=True)
    start = time.time()
    walked = dynamical_matrix(walk_calc, hosted, result.eigenvalues, density,
                              result.becsum, **OPTIONS)
    assert len(calls) == 1, "the walked arm took the whole-k route"
    print(f"walked matrix {time.time() - start:.0f} s, converged {walked.converged}",
          flush=True)
    print(f"MATRIX max = {np.abs(whole.matrix).max():.6e}, walked against whole "
          f"relative {relative(walked.matrix, whole.matrix):.3e}; frequencies "
          f"{np.abs(np.sort(walked.frequencies) - np.sort(whole.frequencies)).max():.3e} cm^-1",
          flush=True)
    print("frequencies whole", np.sort(whole.frequencies))
    del whole, walked
    jax.clear_caches()

if flags.get("raman") == "1":
    from defuqumat.response.electrostriction import refined_states
    from defuqumat.response.nonlinear import raman_tensors

    calls.clear()
    start = time.time()
    whole = raman_tensors(whole_calc, result, born_charges=True, keep_internals=True,
                          **OPTIONS)
    assert whole.displacement.walked is None
    print(f"whole raman {time.time() - start:.0f} s, converged {whole.converged}",
          flush=True)
    eigenvalues, psi = refined_states(whole_calc, result)
    matrix_whole = dynamical_matrix(whole_calc, psi, eigenvalues, density,
                                    result.becsum, response=whole.displacement,
                                    **OPTIONS)
    assert not calls
    start = time.time()
    walked = raman_tensors(walk_calc, dataclasses.replace(result, wavefunctions=hosted),
                           born_charges=True, keep_internals=True, **OPTIONS)
    assert walked.displacement.walked is not None
    print(f"walked raman {time.time() - start:.0f} s, converged {walked.converged}",
          flush=True)
    matrix_walked = dynamical_matrix(walk_calc, None, result.eigenvalues, density,
                                     response=walked.displacement, **OPTIONS)
    assert len(calls) == 1
    print(f"RAMAN max = {np.abs(whole.raman).max():.6e}, walked against whole relative "
          f"{relative(walked.raman, whole.raman):.3e}; Born "
          f"{relative(walked.field.born_charges, whole.field.born_charges):.3e}; "
          f"kept matrix {relative(matrix_walked.matrix, matrix_whole.matrix):.3e}; "
          f"translational residue {whole.translational_residue:.3e}", flush=True)
    from defuqumat.response.spectra import vibrational_spectrum
    spectrum_whole = vibrational_spectrum(whole_calc, result, raman=whole,
                                          phonons=matrix_whole)
    spectrum_walked = vibrational_spectrum(
        walk_calc, dataclasses.replace(result, wavefunctions=hosted), raman=walked,
        phonons=matrix_walked)
    order_a = np.argsort(spectrum_whole.frequencies)
    order_b = np.argsort(spectrum_walked.frequencies)
    print("frequencies", np.asarray(spectrum_whole.frequencies)[order_a])
    print("activity whole ", np.asarray(spectrum_whole.raman_activity)[order_a])
    print("activity walked", np.asarray(spectrum_walked.raman_activity)[order_b])
    a = np.asarray(spectrum_whole.raman_activity)[order_a]
    b = np.asarray(spectrum_walked.raman_activity)[order_b]
    print(f"ACTIVITY per mode, walked against whole, relative to the largest "
          f"{np.abs(a - b).max() / np.abs(a).max():.3e}", flush=True)
    del whole, walked
    jax.clear_caches()

if flags.get("sprime") == "1" and whole_calc.is_ultrasoft:
    # S' three ways: (1) the jvp in the positions of <psi_m|S(x)|psi_n> through the
    # Hamiltonian's own apply_s, the operator the SCF solved with; (2) the whole-k
    # overlap_derivatives; (3) the walked mixed pass, chunk by chunk.
    from defuqumat.batching import k_chunks
    from defuqumat.forces.chunked import _rows_of, row_leaves
    from defuqumat.forces.energy import hoisted
    from defuqumat.response.phonon import occupied_counts, overlap_derivatives
    from defuqumat.response.velocity import over_kpoints

    nocc = occupied_counts(whole_calc)
    nocc = int(nocc[0] if hasattr(nocc, "__len__") else nocc)
    psi = jnp.asarray(result.wavefunctions)[:, :, :nocc]
    positions = jnp.asarray(system.structure.positions)
    potential = whole_calc.potential(density)
    _, ddd_paw = whole_calc.onecenter(result.becsum)
    eig = jnp.asarray(result.eigenvalues)
    eig = eig[None] if eig.ndim == 2 else eig
    weights, _ = whole_calc.occupations(eig)
    weights = np.asarray(weights)
    if weights.ndim == 2:
        weights = weights[None]

    def gram(pos):
        hams = whole_calc.at_positions(pos).hamiltonian(potential.v_scf, ddd_paw)
        spsi = over_kpoints(hams[0], psi[0], None, overlap=True)
        return jnp.einsum("kmg,kng->kmn", psi[0].conj(), spsi)[None]

    solver = types.SimpleNamespace(psi=psi, occupied_counts=(nocc,), smearing=None)
    reference = overlap_derivatives(whole_calc, solver, positions)
    passes = chunked_phonon._phonon_passes(walk_calc, (nocc, (nocc,), None))
    big = hoisted(walk_calc)
    worst_h = worst_w = 0.0
    for atom in range(positions.shape[0]):
        for cart in range(3):
            tangent = jnp.zeros_like(positions).at[atom, cart].set(1.0)
            operator = np.asarray(jax.jvp(gram, (positions,), (tangent,))[1])
            ref = np.asarray(reference[atom, cart])
            scale = np.abs(operator).max()
            worst_h = max(worst_h, float(np.abs(ref - operator).max() / scale))
            for rows, live in k_chunks(nk, kb):
                w = np.array(weights[:, rows])
                w[:, live:] = 0.0
                overlap, _, _ = passes["mixed"](
                    big, row_leaves(walk_calc, rows), positions, tangent,
                    _rows_of(np.asarray(result.wavefunctions), rows), jnp.asarray(w))
                worst_w = max(worst_w, float(np.abs(
                    np.asarray(overlap)[:, :live] - operator[:, rows[:live]]).max()
                    / scale))
    print(f"SPRIME: overlap_derivatives against the jvp of apply_s {worst_h:.3e}; "
          f"the walked mixed pass against the jvp of apply_s {worst_w:.3e}", flush=True)
