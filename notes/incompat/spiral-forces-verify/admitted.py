"""Which unmeasured spiral regimes the setup and the force guard admit. No SCF.

The two-oxygen spiral (``o2-chain-spiral-us.in``) with: the fully-relativistic
ultrasoft dataset at ``soc_scale = 0`` plus ``U``; PAW plus ``U`` and ``J``;
ultrasoft ``ortho-atomic`` plus ``J``; PBE ultrasoft with an explicit
``noncollinear_gga = 'kubler'``. For each, whether ``Calculation`` builds and
whether ``reject_spinor_spiral`` and ``require_a_differentiable_cell`` pass.

    PYTHONPATH=<worktree> py1.sh admitted.py
"""
from pathlib import Path

import defuqumat

ROOT = Path(__file__).resolve().parents[3]
print("defuqumat from", defuqumat.__file__, flush=True)

from defuqumat.forces.energy import reject_spinor_spiral  # noqa: E402
from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf import Calculation  # noqa: E402
from defuqumat.stress.energy import require_a_differentiable_cell  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

BASE = (ROOT / "tests/data/qe/o2-chain-spiral-us.in").read_text()
CASES = {
    "fully-relativistic US + U atomic": (
        ("O.pz-rrkjus.UPF", "O.rel-pbe-n-rrkjus_psl.1.0.0.UPF"),
        "    lspinorb = .true., soc_scale = 0.0\n", "HUBBARD {atomic}\nU O-2p 4.0\n"),
    "PAW + U and J atomic": (
        ("O.pz-rrkjus.UPF", "O.pz-kjpaw.UPF"), "", "HUBBARD {atomic}\nU O-2p 4.0\nJ O-2p 1.0\n"),
    "US + U and J ortho-atomic": (
        None, "", "HUBBARD {ortho-atomic}\nU O-2p 4.0\nJ O-2p 1.0\n"),
    "PBE US, noncollinear_gga = 'kubler'": (
        ("O.pz-rrkjus.UPF", "O.pbe-rrkjus.UPF"), "    noncollinear_gga = 'kubler'\n", ""),
}
for name, (swap, system_extra, card) in CASES.items():
    text = BASE if swap is None else BASE.replace(*swap)
    text = text.replace("    noncolin = .true.\n", "    noncolin = .true.\n" + system_extra, 1)
    text += card
    try:
        system = build_system(parse_pw_input(text))
        pseudos = tuple(read_upf(ROOT / "tests/data/pseudo" / s.pseudo_file)
                        for s in system.structure.species)
        calculation = Calculation(system, pseudos)
    except Exception as error:
        print(f"{name}: setup refuses: {type(error).__name__}: {str(error)[:200]}", flush=True)
        continue
    for gate in (reject_spinor_spiral, require_a_differentiable_cell):
        try:
            gate(calculation)
            print(f"{name}: {gate.__name__} passes", flush=True)
        except Exception as error:
            print(f"{name}: {gate.__name__} refuses: {str(error)[:160]}", flush=True)
