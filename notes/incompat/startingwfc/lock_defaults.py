"""The 4x4x1 lock cell at the real defaults: no memory_mode, no startingwfc.

On a CPU the default is memory mode, which builds the start through the
streamed path, where ``lock.py`` (``memory_mode = 'speed'``) does not. A plain
``get_scf()`` must reach -259.4077281706 Ry.
"""
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "notes" / "incompat" / "I3-debug"))

import defuqumat  # noqa: E402
import harness as H  # noqa: E402
from defuqumat import Calculator  # noqa: E402

print(f"defuqumat from {defuqumat.__file__}", flush=True)
warnings.simplefilter("ignore")
text = H.input_text("scalar", [12.0, 96.0], None)
t0 = time.time()
calc = Calculator.from_text(text, pseudo_dir=H.PSEUDO, conv_thr=1e-14,
                            max_iterations=300, verbose=True, announce=False)
scf = calc.get_scf()
c = calc.calculation
print(f"memory_mode default: k_batch {c.k_batch}, wfc_store "
      f"{getattr(c, 'wfc_store', None)}; E = {scf.total_energy:.10f} Ry, "
      f"{scf.iterations} it, accuracy {scf.accuracy:.2e}, converged {scf.converged}, "
      f"{time.time() - t0:.0f} s, peak {H.peak_gb():.2f} GB", flush=True)
