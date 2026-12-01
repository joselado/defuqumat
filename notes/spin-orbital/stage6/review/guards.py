"""Second read of Stage 6b: does the frozen landscape refuse a total that is not a functional?

``dE/dq`` refuses a potential-only functional and ``nosource`` (``forces/spiral.py``),
since the reported total is then not the value of anything the SCF minimised. The
frozen landscape rests on the same stationarity. A stand-in result is enough: a
guard fires before the result is read, and a call that passes every guard ends
with the ``AttributeError`` of the first read (the test of the guards in
``tests/unit/test_spiral_transport.py`` uses the same control).
"""
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runs"))
import stage6  # noqa: E402

from defuqumat.workflows.spiral import frozen_spiral_landscape  # noqa: E402

CASES = {
    "plain (control)": lambda text: text,
    "B_field (control, refused today)": lambda text: text.replace(
        "nosym = .true.", "nosym = .true.\n    B_field(1) = 0.001"),
    "input_dft = 'tb09'": lambda text: text.replace(
        "nosym = .true.", "nosym = .true.\n    input_dft = 'tb09'"),
    "input_dft = 'tb09', kubler": lambda text: text.replace(
        "nosym = .true.", "nosym = .true.\n    input_dft = 'tb09'\n    noncollinear_gga = 'kubler'"),
    "nosource = .true.": lambda text: text.replace(
        "nosym = .true.", "nosym = .true.\n    nosource = .true."),
}
for name, change in CASES.items():
    for cell in (stage6.h_plain, stage6.h_u):
        text = change(cell(0.25))
        assert name.startswith("plain") or text != cell(0.25)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                system, pseudos = stage6.build(text)
                frozen_spiral_landscape(system, pseudos, SimpleNamespace(system=system),
                                        [(0.0, 0.0, 0.31)])
            outcome = "returned"
        except AttributeError as error:
            outcome = f"passed every guard (AttributeError: {str(error)[:60]})"
        except Exception as error:  # noqa: BLE001
            outcome = f"refused: {type(error).__name__}: {str(error)[:110]}"
        print(f"{name:34s} {cell.__name__:8s} {outcome}", flush=True)
