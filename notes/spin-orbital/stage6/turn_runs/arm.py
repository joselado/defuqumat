"""One arm of the measurement: ``python arm.py A0`` ... ``B5``.

Cell A starts from the held 90 degree state (``held.npz``) in the free system and
counts against ``fm.npz``. Cell B starts from ``o2.npz`` with the second atom's
phase moved by 40 degrees (``o2start.npz``, written by ``bstart.py``) and counts
against ``o2.npz``. Cell C starts from ``cstart.npz`` (``cprep.py``), an ordered
state of the PAW + U chain still turning, and is counted by ``summary.py``. Every
arm runs to ``conv_thr = 1e-13`` or 600 iterations (800 on cell C).
"""
import sys

from common import fe_system, o2_system, o2c_system, load_state, run_arm

label = sys.argv[1]
cell, arm = label[0], label[1:]
ARMS = {
    "0": dict(),
    "1": dict(mixing_mode="adaptive", mixing_beta=0.05),
    # The arms of the record ran with the first version's absolute stop, 1e-6 Ry/rad;
    # the default is sqrt(conv_thr) since the second read.
    "2": dict(turn_sites=True, site_torque_conv_thr=1e-6),
    "3": dict(turn_sites=True, site_turn_history="drop", site_torque_conv_thr=1e-6),
    "4": dict(turn_sites=True, site_turn_start=1e-5, site_torque_conv_thr=1e-6),
    "5": dict(turn_sites=True, mixing_mode="adaptive", mixing_beta=0.05,
              site_torque_conv_thr=1e-6),
}
options = dict(ARMS[arm[0]])
for extra in sys.argv[2:]:
    key, value = extra.split("=")
    options[key] = type(options.get(key, 0.0))(value) if key in options else eval(value)
if cell == "A":
    system, pseudos = fe_system()
    rho, becsum, _, _ = load_state("held")
    _, _, _, reference = load_state("fm")
    conv_cell = 1e-9
elif cell == "B":
    system, pseudos = o2_system()
    rho, becsum, _, _ = load_state("o2start")
    _, _, _, reference = load_state("o2")
    conv_cell = 1e-10
else:
    # Cell C: no reference before the arms (the Opus review); counted afterwards
    # by summary.py against the reference the arms define.
    system, pseudos = o2c_system()
    rho, becsum, ns, _ = load_state("cstart")
    options["starting_ns"] = ns
    reference = None
    conv_cell = 1e-10
maximum = 800 if cell == "C" else 600
run_arm(label + "".join("_" + e for e in sys.argv[2:]), system, pseudos, reference,
        conv_cell, starting_density=rho, starting_becsum=becsum, conv_thr=1e-13,
        max_iterations=maximum, **options)
