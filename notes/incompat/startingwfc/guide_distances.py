"""The two distances ``ground-state.md`` quotes for its ``becsum_conv_thr`` snippet.

Each loose run (``conv_thr = 1e-6``, with and without ``becsum_conv_thr = 1e-7``)
against the same cell converged at ``conv_thr = 1e-12``, from the same start. The
page said 7.7e-8 and 1.8e-13 Ry before the start changed.
"""
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))

warnings.simplefilter("ignore")
from guide_snippets import PAW, PSEUDO, Calculator  # noqa: E402  (runs nothing: guarded)

for start in ("atomic+random", "atomic"):
    silicon = Calculator.from_text(PAW, PSEUDO, startingwfc=start, announce=False)
    tight = silicon.get_scf(conv_thr=1e-12).total_energy
    loose = silicon.get_scf(conv_thr=1e-6).total_energy
    held = silicon.get_scf(conv_thr=1e-6, becsum_conv_thr=1e-7).total_energy
    print(f"{start}: E(1e-12) = {tight:.13f} Ry, loose - tight = {loose - tight:.2e} Ry, "
          f"with becsum_conv_thr - tight = {held - tight:.2e} Ry", flush=True)
