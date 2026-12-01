"""What to do with the mixer history at a per-atom turn: drop, rotate, keep, or mix the angles.

Iterations of the toy SCF of ``toy.py`` with the code's own ``AndersonMixer``
(flat fit) and ``AdaptiveMixer``. The plain run stops on ``dr2 < conv_thr``; a
run with turns also needs the acting torque below ``torque_thr``. ``dE`` is
against a plain run converged to ``dr2 < 1e-22``.

Cells: a magnetic pair with ligands started 90 and 30 degrees apart (the fixed
point is collinear), a ring of three unequal sites along a chain (collinear
ferrimagnet at the end), and a molecule of three unequal sites whose fixed point
is not collinear (144, 131 and 85 degrees). ``soft`` raises U, so the exchange
that holds the angles is smaller against the onsite splitting.

Start rules: ``always`` turns at every iteration, ``steady`` when the torque
changed by less than a tenth since the last iteration, ``dr2<1e-6`` when the
residual is below that (the rule of ``OrientationStepper``).
"""
import sys
import warnings
import numpy as np
import defuqumat
from defuqumat.scf.mixing import AndersonMixer, AdaptiveMixer
from toy import Chain, pair_model, triangle_model, canted_start, run, angles

warnings.simplefilter("ignore")
print("defuqumat from", defuqumat.__file__)
CONV, TORQUE = 1e-14, 1e-8
RULES = {"always": dict(start_rule="accuracy", start=1e9),
         "steady": dict(start_rule="steady"),
         "dr2<1e-6": dict(start_rule="accuracy", start=1e-6)}


def molecule(u=1.0):
    return Chain(eps=[0, 0.1, -0.1], u=[6 * u, 6.5 * u, 5.5 * u],
                 hops=[(0, 1, -1.0, 0), (1, 2, -0.8, 0), (2, 0, -0.9, 0)],
                 nelec=3.0, nk=1, temperature=0.05)


def pair(u=6.0):
    hops = [(0, 1, -1.0, 0), (1, 2, -1.0, 0), (2, 3, -1.0, 0), (3, 0, -1.0, 1)]
    return Chain(eps=[0.0, -3.0, 0.0, -3.0], u=[u, 0.5, u, 0.5], hops=hops, nelec=6.0)


three = {0: [1, 0, 0], 1: [0.3, 1, 0], 2: [0.2, -0.4, 1]}
part = np.array([[1, .5, 0, .5], [0, .5, 1, .5]], float)
CASES = {
    "pair 90": (pair(), {0: [1, 0, 0], 2: [0, 1, 0]}, [1., 2., 1., 2.], [0, 2], part),
    "pair 30": (pair(), {0: [1, 0, 0], 2: [np.cos(np.pi / 6), np.sin(np.pi / 6), 0]},
                [1., 2., 1., 2.], [0, 2], part),
    "pair 90 soft": (pair(12.0), {0: [1, 0, 0], 2: [0, 1, 0]}, [1., 2., 1., 2.], [0, 2], part),
    "ring": (triangle_model(), three, None, [0, 1, 2], np.eye(3)),
    "molecule": (molecule(), three, None, [0, 1, 2], np.eye(3)),
    "molecule soft": (molecule(2.0), three, None, [0, 1, 2], np.eye(3)),
}
MIXERS = {"anderson 0.3": lambda: AndersonMixer(beta=0.3),
          "anderson 0.7": lambda: AndersonMixer(beta=0.7),
          "adaptive 0.05": lambda: AdaptiveMixer(beta=0.05)}

wanted = sys.argv[1:] or list(CASES)
for name in wanted:
    model, directions, charge, sites, weights = CASES[name]
    x0 = canted_start(model, directions, charge=charge)
    ref = run(model, x0, AndersonMixer(beta=0.3), conv_thr=1e-22, maxiter=40000)
    a = angles(ref["x"], sites)
    print(f"\n== {name}: reference E = {ref['energy']:.12f} ({ref['iterations']} it), angles "
          + " ".join(f"{a[i, j]:.3f}" for i in range(len(sites)) for j in range(i + 1, len(sites))),
          flush=True)
    for label, make in MIXERS.items():
        plain = run(model, x0, make(), conv_thr=CONV, maxiter=8000)
        print(f"  {label:14s} plain: {plain['iterations']:5d} it  dE {plain['energy'] - ref['energy']:+.1e}")
        histories = (["drop", "rotate", "keep", "joint"] if "anderson" in label
                     else ["drop", "rotate-adaptive", "keep"])
        for history in histories:
            cells = []
            for rule, kw in RULES.items():
                r = run(model, x0, make(), weights=weights, history=history, conv_thr=CONV,
                        torque_thr=TORQUE, maxiter=3000, stepper_kw=kw)
                same = abs(r["energy"] - ref["energy"]) < 1e-10
                flag = "" if r["converged"] and same else ("!other" if r["converged"] else "!none")
                cells.append(f"{rule} {r['iterations']:5d}/{r['steps']:<4d}{flag:6s}")
            print(f"    {history:16s} " + "  ".join(cells), flush=True)
print("\ncells are iterations/turns; !none did not converge in 3000, !other converged on another "
      "stationary state")
