"""Three checks of the bare response on FeO 1x1x1, alpha = +0.1 eV on Fe1.

1. history[0] traces at diago_thr_init 1e-10 and at 1e-8 (does chi0 move with the threshold);
2. one fixed-density solve at the ground state's density, ns and becsum, occupied with the
   Fermi level found again, against history[0] (shares the potential, not the SCF loop);
3. a restart with alpha = 0: its first iteration against the ground state's traces.
Also the Hellmann-Feynman slope of the energy in alpha against the occupation.
"""
import os
import time

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator
from defuqumat.io.pwin import parse_pw_input
from defuqumat.scf.driver import run_scf
from defuqumat.system.builder import build_system
from defuqumat.units import RY_TO_EV
from defuqumat.workflows.hubbard_u import plan_response
from defuqumat.workflows.nscf import fixed_density_states

root = os.path.dirname(os.path.dirname(defuqumat.__file__))
feo = os.path.join(root, "docs", "figures", "dft-plus-u_feo", "feo.in")
calc = Calculator.from_file(feo, pseudo_dir=os.path.join(root, "tests", "data", "pseudo"))
plan = plan_response(calc.source_input, (1, 1, 1))
datasets = tuple(calc.pseudos[p] for p in plan.species_parent)
mix = dict(mixing_mode="plain", mixing_beta=0.3)
gs_system = build_system(parse_pw_input(plan.ground))
gs = run_scf(gs_system, datasets, conv_thr=1e-12, **mix)
tr = lambda ns: np.einsum("snmm->ns", np.asarray(ns)).real.sum(axis=1)
print("gs", gs.converged, gs.iterations, "N", tr(gs.ns), flush=True)

for alpha in (0.1, 0.0):
    text = plan.perturbed(2, alpha) if alpha else plan.ground
    system = build_system(parse_pw_input(text))
    for thr in ((1e-10, 1e-8) if alpha else (1e-10,)):
        t = time.time()
        r = run_scf(system, datasets, starting_from=gs, diago_thr_init=thr, conv_thr=1e-12,
                    max_iterations=1, **mix)
        first = np.asarray(r.history[0]["hubbard_traces"]).sum(axis=1)
        print(f"alpha {alpha} thr {thr:g}: first N {first}  minus gs {first - tr(gs.ns)}"
              f"  ({time.time() - t:.1f} s)", flush=True)
    if alpha:
        c, s, eig, psi = fixed_density_states(system, datasets, gs.density, ns=gs.ns,
                                              becsum=gs.becsum, conv_thr=1e-14)
        wg, _ = c.occupations(np.asarray(eig))
        ns = c.occupation_matrix(psi, wg)
        print("fixed-density N", tr(ns), " minus first", tr(ns) - first, flush=True)

energies = {}
for alpha in (0.02, -0.02):
    system = build_system(parse_pw_input(plan.perturbed(2, alpha)))
    r = run_scf(system, datasets, starting_from=gs, diago_thr_init=1e-10, conv_thr=1e-12, **mix)
    energies[alpha] = r.total_energy
slope = (energies[0.02] - energies[-0.02]) / (0.04 / RY_TO_EV)
print(f"dE/dalpha = {slope:.7f}  N(Fe1) at alpha = 0: {tr(gs.ns)[0]:.7f}  "
      f"difference {slope - tr(gs.ns)[0]:.2e}")
