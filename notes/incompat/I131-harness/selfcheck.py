"""I131: the one-shot operator with a U and the coupling both on, at a self-consistent state.

The relaxed run along z and along x at soc_scale = 1, converged tightly, and then one
fixed-density diagonalisation at that run's own density and ns (not turned, not projected:
the state is handed over as it is, transverse texture included). Its band energy must be
the run's own to the run's stop. This is the check that the operator the force theorem
builds with v_ns frozen is the SCF's operator when both a U and the coupling are on.
"""
import json
import os

import jax.numpy as jnp
import numpy as np

import defuqumat
from defuqumat import Calculator
from defuqumat.scf.driver import run_scf
from defuqumat.workflows.anisotropy import _with_quantization_axis
from defuqumat.workflows.nscf import fixed_density_states

print("defuqumat from", defuqumat.__file__, flush=True)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("I131_OUT", os.path.join(HERE, "out"))
CONV = float(os.environ.get("I131_CONV", "1e-14"))
PSEUDO = os.path.join(os.path.dirname(defuqumat.__file__), "..", "tests", "data", "pseudo")
MAXIT = int(os.environ.get("I131_MAXIT", "300"))
calc = Calculator.from_file(os.path.join(HERE, os.environ.get("I131_INPUT", "ni-bct-u.in")),
                           pseudo_dir=PSEUDO)
for name, d in (("z", (0.0, 0.0, 1.0)), ("x", (1.0, 0.0, 0.0))):
    s = _with_quantization_axis(calc.system.with_soc_scale(1.0), d)
    r = run_scf(s, calc.pseudos, conv_thr=CONV, mixing_beta=0.3, max_iterations=MAXIT)
    own = float(np.sum(np.asarray(r.occupations) * np.asarray(r.eigenvalues)))
    nbnd = int(np.asarray(r.eigenvalues).shape[-1])
    calculation, _, eig, _ = fixed_density_states(
        s, calc.pseudos, r.density, nbnd=nbnd, conv_thr=1.0e-12, ns=r.ns, keep_states=False)
    wg, _ = calculation.occupations(jnp.asarray(eig))
    band = float(np.sum(np.asarray(wg) * np.asarray(eig)))
    rec = dict(direction=name, accuracy=float(r.accuracy), iterations=int(r.iterations),
               converged=bool(r.converged), scf_band=own, oneshot_band=band,
               difference=band - own,
               eig_max_diff=float(np.max(np.abs(np.asarray(eig) - np.asarray(r.eigenvalues)))))
    print(json.dumps(rec), flush=True)
    with open(os.path.join(OUT, f"selfcheck-{name}.json"), "w") as f:
        json.dump(rec, f)
