"""Review of Stage 8a, item 4: is the rough part of E(h) the branch of Perdew-Zunger at rs = 1?

``pz_correlation`` (QE's ``pz``) joins a high-density expansion and a Pade form at
``rs = 1``, and the two differ there by 6.41e-5 Ry per electron (unpolarised). A
grid point whose total density crosses ``n1 = 3/(4 pi)`` therefore moves the
energy by ``n1 * jump * dV``, and the force, a derivative, does not see it.

The scan of ``scan_terms.py`` (state m of FeO, O1 by +h n and O2 by -h n, every
run from the centre) with two functionals: ``pz`` (the datasets' own) and
``sla+pw`` (Perdew-Wang, one expression for every rs). At each point: the
energy, the pattern force, the number of dense-grid points with ``rs < 1``, and
the energy that the points which crossed ``rs = 1`` since the centre add,
``dV * n1 * (sum_entered jump - sum_left jump)``. If the branch is the cause,
this number is ``E(h) - E(0)`` minus the integral of the pattern force. Usage: pz_branch_scan.py pz|pw [h ...]; SCAN_TAG is added to the name of the output
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from stage8_common import AXES, load_orbitals, seed_per_iron  # noqa: E402
from feo_common import A, PSEUDO  # noqa: E402
from defuqumat import Calculator  # noqa: E402
from defuqumat.units import RY_TO_EV  # noqa: E402

label = sys.argv[1]
points_h = [float(x) for x in sys.argv[2:]] or [-0.04, -0.03, -0.02, -0.01, -0.005, 0.0,
                                                 0.005, 0.01, 0.02, 0.03, 0.04]
functional = {"pz": None, "pw": "sla+pw"}[label]
N1 = 3.0 / (4.0 * np.pi)
TAG = os.environ.get("SCAN_TAG", "")


def feo():
    system = {"starting_magnetization(1)": 0.0, "starting_magnetization(2)": 0.5,
              "starting_magnetization(3)": -0.5, "hubbard_occ(2,1)": 6.0,
              "hubbard_occ(3,1)": 6.0, "nosym": True}
    extra = {} if functional is None else {"functional": functional}
    return Calculator.from_keywords(
        lattice=A * np.array([[0.5, 0.5, 1.0], [0.5, 1.0, 0.5], [1.0, 0.5, 0.5]]),
        atoms=[("O", (0.25, 0.25, 0.25)), ("O", (0.75, 0.75, 0.75)),
               ("Fe1", (0, 0, 0)), ("Fe2", (0.5, 0.5, 0.5))],
        pseudos={"O": "O.pz-rrkjus.UPF", "Fe1": "Fe.pz-nd-rrkjus.UPF",
                 "Fe2": "Fe.pz-nd-rrkjus.UPF"}, pseudo_dir=PSEUDO,
        ecut=30.0 * RY_TO_EV, ecutrho=240.0 * RY_TO_EV, kmesh=(2, 2, 2), nbands=20,
        smearing=0.01 * RY_TO_EV, spin="collinear",
        hubbard={"U": {"Fe1-3d": 4.3, "Fe2-3d": 4.3}},
        qe={"system": system,
            "electrons": {"mixing_mode": "plain", "mixing_beta": 0.3, "conv_thr": 1e-9}},
        **extra)


def grid_fields(child, result):
    """On the dense grid: the mask ``rs < 1`` and the jump of the correlation at ``rs = 1``."""
    import jax.numpy as jnp
    calculation = child.calculation
    rho = np.real(np.asarray(result.density))
    volume = float(calculation.system.cell.volume)
    dv = volume / rho[0].size
    as_pair = float((rho[0] + rho[1]).sum() * dv)
    as_total = float(rho[0].sum() * dv)
    # The XC is handed (up, down); say which reading integrates to 28 electrons.
    pair = abs(as_pair - 28.0) < abs(as_total - 28.0)
    total = rho[0] + rho[1] if pair else rho[0]
    moment = rho[0] - rho[1] if pair else rho[1]
    core = calculation.rho_core
    if core is not None:
        total = total + np.real(np.asarray(core))
    inside = total > N1
    zeta = np.clip(moment / np.where(np.abs(total) > 1e-10, total, 1.0), -1.0, 1.0)
    f = calculation.functional
    n = np.full(zeta.shape, N1)
    # Correlation alone: the exchange is one expression, and it has no jump.
    high = np.asarray(f.correlation_spin(jnp.asarray(n * (1 + 1e-9)), jnp.asarray(zeta)))
    low = np.asarray(f.correlation_spin(jnp.asarray(n * (1 - 1e-9)), jnp.asarray(zeta)))
    return {"inside": inside, "jump": high - low, "zeta": zeta, "dv": dv, "pair": pair,
            "electrons": as_pair if pair else as_total, "has_core": core is not None}


def branch_record(fields, centre_fields):
    """Points with ``rs < 1``, and the energy the branch adds there.

    ``branch_energy`` is ``dV n1 sum_inside jump``. ``branch_membership`` is the
    part of its change from the centre that comes from points that crossed
    ``rs = 1``: the points that entered, minus the points that left. This is
    the part that a derivative at a fixed set of points does not see.
    """
    inside, jump, dv = fields["inside"], fields["jump"], fields["dv"]
    inside0, jump0 = centre_fields["inside"], centre_fields["jump"]
    entered = inside & ~inside0
    left = inside0 & ~inside
    membership = dv * N1 * (jump[entered].sum() - jump0[left].sum())
    return {"n_inside": int(inside.sum()), "n_grid": int(inside.size), "dv": dv,
            "density_is_pair": bool(fields["pair"]), "electrons": fields["electrons"],
            "branch_energy": float(dv * N1 * jump[inside].sum()),
            "branch_membership": float(membership),
            "n_entered": int(entered.sum()), "n_left": int(left.sum()),
            "mean_jump": float(jump[inside].mean()) if inside.any() else 0.0,
            "mean_abs_zeta_inside": float(np.abs(fields["zeta"][inside]).mean())
            if inside.any() else 0.0,
            "has_core": fields["has_core"]}


orb = load_orbitals()
n = AXES["[11-2]"]
calc = feo()
print("functional", calc.calculation.functional.name, flush=True)
seed = seed_per_iron(calc, [orb["egp"], orb["a1g"]])
t0 = time.time()
centre = calc.get_scf(starting_ns=seed, conv_thr=1e-12, max_iterations=300)
print(f"centre: E {centre.total_energy:.10f}, {centre.iterations} it, converged "
      f"{centre.converged}, {time.time() - t0:.0f} s", flush=True)
positions = np.asarray(calc.system.structure.positions)
centre_fields = grid_fields(calc, centre)
points = []
for h in points_h:
    t = time.time()
    if h == 0.0:
        child, result = calc, centre
    else:
        moved = positions.copy()
        moved[0] += h * n
        moved[1] -= h * n
        child = calc.with_positions(moved)
        result = child.get_scf(conv_thr=1e-12, max_iterations=300)
    f = np.asarray(child.get_forces().forces)
    slope = -float((f[0] - f[1]) @ n)
    record = {"h": h, "energy": float(result.total_energy), "slope": slope,
              "converged": bool(result.converged), "iterations": int(result.iterations),
              "terms": {k: float(v) for k, v in result.energy_terms.items()},
              "ns_from_centre": float(np.linalg.norm(np.asarray(result.ns)
                                                     - np.asarray(centre.ns)))}
    record.update(branch_record(grid_fields(child, result), centre_fields))
    points.append(record)
    print(f"h {h:+.3f}: E {record['energy']:.10f}, dE/dh {slope:+.9e}, "
          f"{record['iterations']} it, inside {record['n_inside']} (+{record['n_entered']} "
          f"-{record['n_left']}), branch {record['branch_energy']:.9e}, crossed "
          f"{record['branch_membership']:+.3e}, {time.time() - t:.0f} s", flush=True)
    json.dump(points, open(f"{HERE}/pz_branch_scan_{label}{TAG}.json", "w"), indent=1)
for a, b in zip(points[:-1], points[1:]):
    de = b["energy"] - a["energy"]
    trap = 0.5 * (a["slope"] + b["slope"]) * (b["h"] - a["h"])
    db = b["branch_membership"] - a["branch_membership"]
    print(f"[{a['h']:+.3f}, {b['h']:+.3f}]: dE {de:+.6e}, trapezoid {trap:+.6e}, "
          f"difference {de - trap:+.2e}, points that crossed rs = 1 give {db:+.2e}, inside "
          f"{b['n_inside'] - a['n_inside']:+d}", flush=True)
