"""The cells of the spinor route identities (``PLAN.md`` P229), shared by two slow files.

``tests/regression/test_streamed_third.py`` (the Raman tensors and the spectrum) and
``tests/regression/test_streamed_phonons.py`` (the matrix solved alone) walk a
nonmagnetic spinor against the whole-k route on one ground state. The cells, the
ground state and the counter of the walked assembly live here so that the two files
read one definition. ``tests/unit/test_spinor_walk_routing.py`` builds every cell with
no SCF, so a typo in a cell is caught without running the slow identities.
"""

import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"

#: ``id: (case, &system overrides, unshifted n n n mesh or None, keep a wedge)``.
#: A wedge sets ``nosym`` and ``noinv`` off whatever the file says; every other
#: cell runs under ``nosym`` and ``noinv``. Se is taken at 12 Ry (8 for its Raman
#: wedge) for its cost, since a route identity holds at any cutoff; the fully
#: relativistic ultrasoft AlAs pair is the one cell where a wrong spin rule of
#: ``qq_so`` reads differently (the second read of the plan, finding 2).
CELLS = {
    "alas-nc": ("alas-raman", {"noncolin": True}, 2, False),
    "alas-nc-wedge": ("alas-raman-wedge", {"noncolin": True}, None, True),
    "si-us": ("si-us-nosym", {"noncolin": True}, None, False),
    "si-us-wedge": ("si-us-nosym", {"noncolin": True}, None, True),
    "si-us-wedge-shifted": ("si-epsilon-us",
                            {"noncolin": True, "ecutwfc": 12.0, "ecutrho": 96.0},
                            None, True),
    "si-paw": ("si-paw-nosym", {"noncolin": True}, None, False),
    "si-paw-wedge": ("si-epsilon-paw", {"noncolin": True}, None, True),
    "se-soc-12ry": ("se-trigonal-soc", {"ecutwfc": 12.0, "ecutrho": 48.0}, None,
                    False),
    "se-soc-12ry-wedge": ("se-trigonal-soc", {"ecutwfc": 12.0, "ecutrho": 48.0},
                          None, True),
    "se-soc-8ry-wedge": ("se-trigonal-soc", {"ecutwfc": 8.0, "ecutrho": 32.0}, None,
                         True),
    "alas-us-rel": ("alas-epsilon-us-soc", {"ecutwfc": 20.0, "ecutrho": 160.0}, 2,
                    False),
}


def spinor_case(cell: str):
    """``(system, pseudos)`` of one cell of :data:`CELLS`, no SCF."""
    from defuqumat.io.pwin import read_pw_input
    from defuqumat.pseudo import read_upf
    from defuqumat.system import build_system

    case, overrides, kmesh, wedge = CELLS[cell]
    text = (DATA / "qe" / f"{case}.in").read_text()
    if kmesh is not None:
        text = re.sub(r"(K_POINTS[^\n]*\n)[^\n]*\n",
                      rf"\g<1> {kmesh} {kmesh} {kmesh} 0 0 0\n", text)
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as handle:
        handle.write(text)
    try:
        parsed = read_pw_input(handle.name)
    finally:
        os.unlink(handle.name)
    namelist = parsed.namelists["system"]
    namelist.update({"nosym": not wedge, "noinv": not wedge})
    namelist.update(overrides)
    system = build_system(parsed)
    pseudos = tuple(read_upf(DATA / "pseudo" / s.pseudo_file)
                    for s in system.structure.species)
    return system, pseudos


@lru_cache(maxsize=2)
def spinor_ground(cell: str):
    """``(system, pseudos, result)``: one converged spinor state for both arms."""
    from defuqumat.scf import Calculation, run_scf

    system, pseudos = spinor_case(cell)
    calculation = Calculation(system, pseudos, memory_mode="speed")
    assert calculation.noncolin and calculation.nspin_mag == 1
    result = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-12,
                     max_iterations=300)
    assert result.converged
    return system, pseudos, result


def counted_assembly(monkeypatch):
    """Count the walked assembly, so a response solved again whole-k cannot pass."""
    from defuqumat.response import chunked_phonon

    calls = []
    original = chunked_phonon.StreamedDisplacements.force_constants

    def counted(self, *args, **keywords):
        calls.append(1)
        return original(self, *args, **keywords)

    monkeypatch.setattr(chunked_phonon.StreamedDisplacements, "force_constants",
                        counted)
    return calls
