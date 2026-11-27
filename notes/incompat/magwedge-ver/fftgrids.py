"""Verifier, no SCF: the FFT grids of the symmetric and the nosym/noinv hcp and fcc Ni cells.

scf_pair.py and scf_pair2.py found the symmetric hcp SCF 6.66e-5 Ry above its nosym/noinv
twin, with and without a moment, and fcc Ni equal to 2e-11. build_basis sizes the FFT box to
be commensurate with the fractional translations, and a nosym run has none (QE's fft_fact):
are the two hcp runs on different grids?
"""
from pathlib import Path

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat.basis.builder import build_basis
from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system
from defuqumat.system.symmetry import find_symmetries

CASES = Path(defuqumat.__file__).resolve().parents[1] / "tests" / "data" / "qe"
HCP = Path(__file__).resolve().parent / "scf_pair2.py"
text = HCP.read_text().split('TEXT = """', 1)[1].split('"""', 1)[0]
cells = {
    "hcp Ni": (text.format(extra=""), text.format(extra=" nosym = .true., noinv = .true.,")),
    "fcc Ni": ((CASES / "ni-soc-nosym.in").read_text().replace(" nosym = .true.,", ""),
               (CASES / "ni-soc-nosym.in").read_text()),
}
for name, (symmetric, nosym) in cells.items():
    grids = []
    for label, source in (("symmetric", symmetric), ("nosym", nosym)):
        system = build_system(parse_pw_input(source))
        basis = build_basis(system)
        grids.append(tuple(basis.dense.grid))
        print(f"{name} {label}: dense grid {tuple(basis.dense.grid)}, smooth "
              f"{tuple(basis.smooth.grid)}, fft factors "
              f"{find_symmetries(system.cell, system.structure).fft_factors() if not system.nosym else (1, 1, 1)}")
    print(f"   same grid: {grids[0] == grids[1]}")
