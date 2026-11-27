"""dq.py pwx's numbers against the pw.x references, read with the calls the slow tests use.

    PYTHONPATH=$PWD $PY1 notes/incompat/lelfield-soc-harness/check_refs.py
"""

import json
from pathlib import Path

import defuqumat

print("defuqumat from", defuqumat.__file__)

import numpy as np

from defuqumat.io import read_qe_output

HERE = Path(__file__).resolve().parent
CASES = HERE.parents[2] / "tests" / "data" / "qe"
SOC = "se-trigonal-soc-lelfield"


def reference_dipoles(name):
    text = (CASES / f"reference.out.{name}").read_text()
    electronic = float(text.rsplit("Electronic Dipole per cell (Ry a.u.)", 1)[1].split()[0])
    ionic = float(text.rsplit("Ionic Dipole per cell (Ry a.u.)", 1)[1].split()[0])
    return electronic, ionic


ours = json.loads((HERE / "dq-pwx.json").read_text())
for key, suffix in (("zero", "-zero"), ("field", ""), ("double", "-2")):
    reference = read_qe_output(CASES / f"reference.out.{SOC}{suffix}")
    electronic, ionic = reference_dipoles(f"{SOC}{suffix}")
    mine = ours[key]
    print(f"{key:6s}: total {mine['total']:.11f} against {reference.total_energy:.8f}, "
          f"{mine['total'] - reference.total_energy:+.2e} Ry; el_pol {mine['el_pol']:.10f} "
          f"against {electronic:.10f}, {mine['el_pol'] - electronic:+.2e}; ion_pol "
          f"{mine['ion_pol'] - ionic:+.1e}")
    if "forces" in mine:
        gap = np.abs(np.asarray(mine["forces"]) - np.asarray(reference.forces))
        print(f"        forces: max |dF| = {gap.max():.2e} Ry/bohr, in plane "
              f"{gap[:, :2].max():.2e}; pw.x forces\n{np.asarray(reference.forces)}")
control = json.loads((HERE / "dq-control.json").read_text())
electronic, _ = reference_dipoles(SOC)
print(f"control (soc_scale = 0): el_pol {control['field']['el_pol']:.10f}, "
      f"{control['field']['el_pol'] - electronic:+.2e} from pw.x")
