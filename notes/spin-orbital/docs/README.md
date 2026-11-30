# The runs behind the write-up of Stages 0 to 4 (2026-11-30)

The scripts that produced the printed outputs of the guide's new sections, and their logs, run
on D22 at `8c294c69` on one core each through the slot queue (`guide_mapping.py` ran on this
workstation under `py1.sh`, with no SCF). Paths on the remote machine are written `<d22>`.

- `guide_dftu.py`, `guide_dftu2.log`: the DFT+U page, "Which orbital does the electron fill?".
- `guide_mapping.py`: the spin-model page, "Spins and orbitals in one fit".
- `guide_wannier.py`, `guide_wannier.log`: the Wannier page, "The crystal field of a correlated
  shell".
- `nb65_first_run.txt`: the code and printed outputs of the first execution of notebook 65, whose single step from 45 to 60
  degrees ended off the rim (`PLAN.md` P209); the committed notebook seeds the rim instead
  (146 s).
- `diag_rim.py`, `diag_rim.log`: the walk in 5-degree steps near the rim and the rim seed.
