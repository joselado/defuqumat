"""The guards of the turn on real setups, with no SCF (second read).

``test_every_refusal_fires_by_name`` calls ``refuse_turning_sites`` on a
``SimpleNamespace`` whose attribute names the test chose. Several guards read with
a default (``getattr(system, "nosource", False)``, ``getattr(hubbard,
"constraints", None)``, ``getattr(pools, "size", 1)``), which pass silently if
the real name differs. Here each guard meets a real ``Calculation`` built from an
input that carries the regime, and the message it raises is printed.

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage6/review_turn/guards.py
"""
import warnings
from pathlib import Path
from types import SimpleNamespace

warnings.simplefilter("ignore")

import defuqumat  # noqa: E402
from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.parallel import Pools  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf.driver import Calculation  # noqa: E402
from defuqumat.scf.site_turn import refuse_turning_sites  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
DATA = Path(defuqumat.__file__).resolve().parents[1] / "tests" / "data"
FE = (DATA / "qe" / "fe2-canted-nosoc.in").read_text()
ROWS = "STARTING_MOMENTS\n  1.868 0 0\n  0 1.868 0\n"
PARALLEL = "STARTING_MOMENTS\n  0 1.868 0\n  0 1.868 0\n"


def calc(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(DATA / "pseudo" / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos)


def guard(label, text, expect, **over):
    options = dict(mixing_mode="anderson", scf_solver="mixing", mixing_space=None,
                   rotate_moments=False, pools=None, atoms=True)
    options.update(over)
    try:
        calculation = calc(text)
    except Exception as error:  # noqa: BLE001
        print(f"{label:44s} SETUP REFUSED  {type(error).__name__}: {str(error)[:110]}", flush=True)
        return
    try:
        chosen = refuse_turning_sites(calculation, **options)
    except (ValueError, NotImplementedError) as error:
        ok = expect is not None and expect in str(error)
        print(f"{label:44s} {'fires' if ok else 'OTHER':6s} {str(error)[:100]}", flush=True)
        return
    print(f"{label:44s} {'admitted' if expect is None else 'DOES NOT FIRE'} atoms {chosen}",
          flush=True)


def system_line(text, line):
    return text.replace(" &system\n", " &system\n" + line + "\n", 1) if " &system\n" in text \
        else text.replace("&system\n", "&system\n" + line + "\n", 1)


assert "&system" in FE
guard("plain canted pair", FE + ROWS, None)
guard("'atomic fsm direction' (P187's held pair)",
      FE.replace("    nosym = .true.\n", "    nosym = .true.\n"
                 "    constrained_magnetization = 'atomic fsm direction'\n"
                 "    lambda = 0.02\n") + ROWS, "magnetic field")
guard("nosource", system_line(FE, "    nosource = .true.") + ROWS, "nosource")
guard("symmetry on", FE.replace("    nosym = .true.\n", "") + ROWS, "nosym")
guard("k-point pools, a real Pools of size 2", FE + ROWS, "pools",
      pools=Pools(SimpleNamespace(size=2, rank=0)))
guard("PBE, 'kubler', parallel start",
      system_line(system_line(FE, "    input_dft = 'pbe'"), "    noncollinear_gga = 'kubler'")
      + PARALLEL, "signed axis")
guard("PBE, default branch, parallel start",
      system_line(FE, "    input_dft = 'pbe'") + PARALLEL, None)
guard("spin-orbit (fe2-canted-soc.in)", (DATA / "qe" / "fe2-canted-soc.in").read_text() + ROWS,
      "spin-orbit")
bn = (DATA / "qe" / "bn-ldau-noncol.in").read_text().replace(
    "ecutwfc = 35", "ecutwfc = 20").replace("ecutrho = 350.0", "ecutrho = 160.0").replace(
    "3 3 1 0 0 0", "1 1 1 0 0 0").replace(
    # The coupling scaled to zero, so the spin-orbit guard, which comes first, lets it
    # through (a fully relativistic dataset needs lspinorb).
    "lspinorb = .true.", "lspinorb = .true.\n      soc_scale = 0.0")
held = bn.replace(" &system", " &system\n    tensor_moment_penalty = 20.0") + (
    "TENSOR_MOMENTS\n N-2p 1 1 0 0 -0.40\n")
guard("TENSOR_MOMENTS on the spinor BN + U, atoms [0, 1]", held, "constraint on ns",
      atoms=[0, 1])
guard("the same BN + U without the card, atoms [0, 1]", bn, None, atoms=[0, 1])

o2 = (DATA / "qe" / "o2-chain-spiral-us.in").read_text() + "HUBBARD {atomic}\nU O-2p 4.0\n"
guard("the oxygen spiral + U without a card", o2, None)
guard("the oxygen spiral + U with TENSOR_MOMENTS",
      system_line(o2, "    tensor_moment_penalty = 20.0")
      + "TENSOR_MOMENTS\n O-2p 1 1 0 0 -0.40\n", "constraint on ns")
