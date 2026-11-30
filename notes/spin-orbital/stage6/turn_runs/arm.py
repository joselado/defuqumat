"""One arm of the measurement: ``python arm.py A0`` ... ``B5``.

Cell A starts from the held 90 degree state (``held.npz``) in the free system and
counts against ``fm.npz``. Cell B starts from ``o2.npz`` with the second atom's
phase moved by 40 degrees (``o2start.npz``, written by ``bstart.py``) and counts
against ``o2.npz``. Every arm runs to ``conv_thr = 1e-13`` or 600 iterations.
"""
import sys

from common import fe_system, o2_system, load_state, run_arm

label = sys.argv[1]
cell, arm = label[0], label[1:]
ARMS = {
    "0": dict(),
    "1": dict(mixing_mode="adaptive", mixing_beta=0.05),
    "2": dict(turn_sites=True),
    "3": dict(turn_sites=True, site_turn_history="drop"),
    "4": dict(turn_sites=True, site_turn_start=1e-5),
    "5": dict(turn_sites=True, mixing_mode="adaptive", mixing_beta=0.05),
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
else:
    system, pseudos = o2_system()
    rho, becsum, _, _ = load_state("o2start")
    _, _, _, reference = load_state("o2")
    conv_cell = 1e-10
run_arm(label + "".join("_" + e for e in sys.argv[2:]), system, pseudos, reference,
        conv_cell, starting_density=rho, starting_becsum=becsum, conv_thr=1e-13,
        max_iterations=600, **options)
