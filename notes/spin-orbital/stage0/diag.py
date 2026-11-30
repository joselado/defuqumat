"""Why the held runs do not converge: the history of one held SCF, by arm.

    python3 diag.py <arm> [q3] [phi]

The free spiral at ``q3`` (default 0) is the start; then both atoms are held,
A along x and B at ``phi`` (default 0), for 600 iterations. Arms:

* ``adaptive``: Elk's mixer at 0.05, the regime of P187 (``fsm_update = 'elk'``);
* ``noU``: the same without the HUBBARD card;
* ``adaptive02``: Elk's mixer at 0.2;
* ``anderson``: the default mixer at 0.3, which P187 found to run away;
* ``freeelk``: no constraint, Elk's mixer at 0.2 (is it the spiral or the field).

Every 10th iteration prints the history entry's scalars, the angles and lengths
of the site moments, and the charge of the density where the entry has one.
"""

import sys
import warnings

import numpy as np

import chain
from defuqumat.scf import run_scf

warnings.simplefilter("ignore")
arm = sys.argv[1]
q3 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
phi = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
if arm == "noU":
    chain.BASE = chain.BASE.replace("HUBBARD {ortho-atomic}\nU O-2p 4.0\n", "")
    assert "HUBBARD {" not in chain.BASE and "K_POINTS" in chain.BASE
mixer = {"adaptive": ("adaptive", 0.05), "noU": ("adaptive", 0.05),
         "adaptive02": ("adaptive", 0.2), "anderson": ("anderson", 0.3),
         "freeelk": ("adaptive", 0.2)}[arm]

system, pseudos = chain.spiral(q3)
with chain.Clock() as c:
    free = run_scf(system, pseudos, conv_thr=1e-10, max_iterations=200)
chain.summary(f"free q={q3} {arm}", free, c.seconds)
m0 = float(np.mean(chain.angles(free)[1]))

if arm == "freeelk":
    # no constraint: the free spiral under Elk's mixer, from the Anderson state
    system, pseudos = chain.spiral(q3)
else:
    system, pseudos = chain.spiral(q3, rows=[chain.in_plane(m0, 0.0), chain.in_plane(m0, phi)])
print("constraint", system.constrained_magnetization, "fsm_update", getattr(system, "fsm_update", None),
      "lambda", getattr(system, "lambda_", getattr(system, "penalty", None)), flush=True)
with chain.Clock() as c:
    held = run_scf(system, pseudos, starting_from=free, conv_thr=1e-10,
                   mixing_mode=mixer[0], mixing_beta=mixer[1], max_iterations=600,
                   becsum_conv_thr=None if arm in ("anderson", "freeelk2") else 1e-8)
chain.summary(f"held q={q3} phi={phi} {arm}", held, c.seconds)
print("history keys", sorted(held.history[-1].keys()), flush=True)
for h in held.history[::10] + held.history[-1:]:
    scalars = {k: v for k, v in h.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    sm = np.asarray(h.get("site_moments", np.zeros((2, 3))), dtype=float)
    a = np.degrees(np.arctan2(sm[:, 1], sm[:, 0]))
    print("  ", {k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in scalars.items()},
          "angles", np.round(a, 3).tolist(), "|m|", np.round(np.linalg.norm(sm, axis=1), 5).tolist(),
          flush=True)
if held.magnetic_field is not None and held.magnetic_field.atomic is not None:
    print("fields", np.asarray(held.magnetic_field.atomic).tolist(), flush=True)
print("occupations", chain.occupations(held), "charge", chain.charge(held, system), flush=True)
