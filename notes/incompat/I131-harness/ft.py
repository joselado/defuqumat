"""I131 harness, stage B: the force theorem with a U against stage A's runs.

``identity``: at soc_scale = 0 in the one-shot leg every direction must give the
leg's own band energy (the Hamiltonian without the coupling commutes with a
global spin turn), once through ``run_force_theorem`` per direction and once
through ``run_anisotropy`` (the reused, turned calculation). ``scaling <s...>``:
the anisotropy E(x) - E(z) by the force theorem at each soc_scale, to set beside
the relaxed one. Both are run twice: with ``ns`` turned (the lift) and with
``ns`` copied unturned (the control, ``_turned_ns`` replaced by the identity).
"""
import json
import os
import sys
import time

import numpy as np

import defuqumat
from defuqumat import Calculator
from defuqumat.workflows import anisotropy as A

print("defuqumat from", defuqumat.__file__, flush=True)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("I131_OUT", os.path.join(HERE, "out"))
PSEUDO = os.path.join(os.path.dirname(defuqumat.__file__), "..", "tests", "data", "pseudo")
calc = Calculator.from_file(os.path.join(HERE, os.environ.get("I131_INPUT", "ni-bct-u.in")),
                           pseudo_dir=PSEUDO)
system, pseudos = calc.system, calc.pseudos
leg = np.load(os.path.join(OUT, "leg.npz"))
leg_rec = json.load(open(os.path.join(OUT, "leg.json")))
density = leg["density"]
ns = leg["ns"] if system.hubbard else None
if os.environ.get("I131_UNGUARD"):
    # Measuring what the guard refuses (OPEN.md Part XL item 2), never a default.
    A._refuse_hubbard = lambda *args: None
TURN = A._turned_ns
COPY = lambda ns, density, direction: np.asarray(ns)  # noqa: E731
r3 = 1.0 / np.sqrt(3.0)
DIRS = {"z": (0, 0, 1), "x": (1, 0, 0), "y": (0, 1, 0), "111": (r3, r3, r3),
        "-z": (0, 0, -1), "xy": (0.6, 0.8, 0.0)}


def record(name, rec):
    print(json.dumps(rec), flush=True)
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(rec, f)


mode = sys.argv[1]
if mode == "nsrelaxed":
    # The A/B of where the gap comes from: the density frozen as in the force
    # theorem, but ns taken from the relaxed run of the same direction and
    # coupling (already along it, so not turned), with the Hubbard double
    # counting eth(ns) - Re sum(ns v_ns), which no longer cancels between
    # directions. This is the Harris functional at (rho_0 turned, ns_relaxed).
    import jax.numpy as jnp
    from defuqumat.scf.driver import Calculation
    A._turned_ns = COPY
    calculation = Calculation(system, pseudos)
    def dc_of(m):
        eth, v, _ = calculation.hubbard_terms(jnp.asarray(m))
        return float(eth) - float(jnp.real(jnp.sum(jnp.asarray(m) * v))), float(eth), v

    # Two checks of the mode before its numbers are read. (1) The pairing:
    # a central difference of eth along ns_rel - R ns_leg against
    # Re sum(delta v_ns). (2) Fed the leg's ns turned, it must give the force
    # theorem's own free energies, with dc equal for z and x.
    s0 = float(sys.argv[2])
    ns_z = np.load(os.path.join(OUT, f"relaxed-{s0:g}-z.npz"))["ns"]
    delta = ns_z - TURN(ns, density, DIRS["z"])
    h = 1.0e-3
    _, ep, _ = dc_of(ns_z + h * delta)
    _, em, _ = dc_of(ns_z - h * delta)
    _, _, v_z = dc_of(ns_z)
    record("nsrel-pairing", dict(fd=(ep - em) / (2 * h),
                                 pairing=float(jnp.real(jnp.sum(jnp.asarray(delta) * v_z)))))
    leg_free, leg_dc = [], []
    for name in ("z", "x"):
        turned = TURN(ns, density, DIRS[name])
        r = A.run_force_theorem(system, pseudos, density, direction=DIRS[name],
                                soc_scale=s0, ns=turned)
        leg_free.append(r.free_energy)
        leg_dc.append(dc_of(turned)[0])
    record(f"nsrel-legcheck-{s0:g}", dict(soc_scale=s0, free=leg_free, dc=leg_dc))
    for s in [float(x) for x in sys.argv[2:]]:
        free, dc = [], []
        for name in ("z", "x"):
            ns_rel = np.load(os.path.join(OUT, f"relaxed-{s:g}-{name}.npz"))["ns"]
            r = A.run_force_theorem(system, pseudos, density, direction=DIRS[name],
                                    soc_scale=s, ns=ns_rel)
            free.append(r.free_energy)
            dc.append(dc_of(ns_rel)[0])
        record(f"nsrel-{s:g}", dict(soc_scale=s, free=free, dc=dc))
    sys.exit(0)
ARMS = (("turned", TURN), ("copied", COPY)) if system.hubbard else (("turned", TURN),)
for arm, rule in ARMS:
    A._turned_ns = rule
    t0 = time.time()
    if mode == "identity":
        single = {}
        for label, d in DIRS.items():
            r = A.run_force_theorem(system, pseudos, density, direction=d,
                                    soc_scale=0.0, ns=ns)
            single[label] = dict(band=r.band_energy, free=r.free_energy)
        scan = A.run_anisotropy(system, pseudos, density,
                                directions=[DIRS[k] for k in ("z", "x", "y", "111")],
                                soc_scale=0.0, ns=ns)
        record(f"identity-{arm}", dict(
            arm=arm, leg_band=leg_rec["band_energy"], single=single,
            scan_band=[float(x) for x in scan.band_energies],
            seconds=time.time() - t0))
    else:
        for s in [float(x) for x in sys.argv[2:]]:
            scan = A.run_anisotropy(system, pseudos, density,
                                    directions=[DIRS["z"], DIRS["x"]],
                                    soc_scale=s, ns=ns)
            rz, rx = scan.results
            record(f"ft-{s:g}-{arm}", dict(
                arm=arm, soc_scale=s, band=[rz.band_energy, rx.band_energy],
                free=[rz.free_energy, rx.free_energy],
                seconds=time.time() - t0))
