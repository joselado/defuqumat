"""Which bands hold a fixed-density Davidson solve on monolayer NbSe2?

Arms, all on the same SCF density and the same 12-point G-M-K-G path:
  scalar      : nbnd=N, every band at ethr (today's rule)
  topK        : nbnd=N, top K bands at ethr=inf (diagnostic: are they the holdouts?)
  bufB-inf    : nbnd=N+B, buffers at inf (passive, never expanded)
  bufB-loose  : nbnd=N+B, buffers at max(5 ethr, 1e-5) (expanded until loose)
for conv_thr 1e-6 and 1e-10. Records per-k steps and unsettled counts.
"""
import json, sys, time, warnings
from pathlib import Path

import numpy as np
import jax.numpy as jnp

import defuqumat
from defuqumat import Calculator
import defuqumat.workflows.nscf as nscf
import defuqumat.scf.streaming as streaming
from defuqumat.system.kpoints import KPoints

print("defuqumat from", defuqumat.__file__, flush=True)
HERE = Path(__file__).parent  # was run from the session scratchpad on 2026-12-01
REPO = Path("/u/40/ladovj1/data/Documents/programs/claude/defuqumat")
N = 24

INPUT = f"""
 &control
    calculation = 'scf'
    prefix = 'nbse2-probe'
 /
 &system
    ibrav = 4, celldm(1) = 6.5044373210, celldm(3) = 5.2295177223,
    nat = 3, ntyp = 2,
    ecutwfc = {sys.argv[1] if len(sys.argv) > 1 else 60.0},
    occupations = 'smearing', smearing = 'mv', degauss = 0.005,
    nbnd = {N},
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
(HERE / "nbse2-probe.in").write_text(INPUT)

calc = Calculator.from_file(HERE / "nbse2-probe.in", pseudo_dir=REPO / "tests/data/pseudo")
t0 = time.time()
scf = calc.get_scf()
print(f"SCF converged={scf.converged} it={scf.iterations} {time.time()-t0:.0f}s "
      f"npwx={calc.system.basis.npwx if hasattr(calc.system,'basis') else '?'}", flush=True)

# G-M-K-G in crystal coordinates of the reciprocal lattice
verts = np.array([[0, 0, 0], [0.5, 0, 0], [1/3, 1/3, 0], [0, 0, 0]])
kp = KPoints.band_path(verts, [4, 3, 4, 1], calc.system.cell, crystal=True)
print("path points", kp.nk, flush=True)

record = {}
ARM = {}
_orig = streaming.stream_eigenvalues


def patched(calculation, hamiltonians, nbnd, ethr, rows=None):
    vec = ARM.get("vec")
    use = ethr if vec is None else jnp.asarray(vec)
    ev, steps, uns = _orig(calculation, hamiltonians, nbnd, use, rows=rows)
    ARM["steps"] = np.asarray(steps).ravel().tolist()
    ARM["uns"] = np.asarray(uns).ravel().tolist()
    return ev, steps, uns


streaming.stream_eigenvalues = patched
nscf.resolve_wfc_store = lambda *a, **k: "stream"


def run(name, conv, nsolve, vec):
    ARM.clear()
    ARM["vec"] = vec
    t = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = calc.get_bands(kp, nbnd=nsolve, conv_thr=conv)
    dt = time.time() - t
    e = np.asarray(b.eigenvalues)[..., :N]
    record[name] = dict(conv=conv, nsolve=nsolve, time=dt, steps=ARM["steps"],
                        uns=ARM["uns"], e=e.tolist())
    print(f"{name:22s} t={dt:7.1f}s steps max={max(ARM['steps']):3d} "
          f"mean={np.mean(ARM['steps']):5.1f} unsettled={ARM['uns']}", flush=True)
    return e


for conv in (1e-6, 1e-10):
    ethr = nscf.fixed_density_ethr(conv, calc.system.nelec if hasattr(calc.system, 'nelec') else 25.0)
    loose = max(5 * ethr, 1e-5)
    tag = f"c{conv:.0e}"
    print(f"--- conv_thr={conv} ethr={ethr:.2e}", flush=True)
    if conv == 1e-6:
        run("warmup", conv, N, None)  # compile
    run(f"{tag}-scalar", conv, N, None)
    for k in (1, 2, 4):
        run(f"{tag}-top{k}", conv, N, [ethr] * (N - k) + [np.inf] * k)
    for bb in (2, 4, 8):
        run(f"{tag}-buf{bb}-inf", conv, N + bb, [ethr] * N + [np.inf] * bb)
        run(f"{tag}-buf{bb}-loose", conv, N + bb, [ethr] * N + [loose] * bb)

(HERE / "probe_top_bands.json").write_text(json.dumps(record))
print("done", flush=True)
