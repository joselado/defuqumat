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
- `try_things.py`, `try_things.log`: the three new "Things to try" run once. One iron held at 30
  degrees costs +0.851 mRy (both irons +2.058) and the free iron moves to -5.08 degrees; the
  in-plane bond keeps 2 invariants under the 12 operations and 3 under the 4 of the `e_g'` seed;
  the minimised Wannier set keeps the doublets degenerate and moves the minority levels by 0.02
  to 0.32 eV.
- `guide_exchange.py`, `guide_exchange.log`: the spin-model page, "The exchange from one state"
  (FeO 4x4x4, at `cd10de4c`), with the ferromagnet's energy, the Luttinger-Tisza bound and
  `J'(q)` along a line.
- `lt_check.py`, `lt_check.log`: the snippet run again with both vertices, then the eigenvalues
  of `J'(q)` at the three `(1/2, 0, 1/2)` points, and the check that the leading vector at
  `(1/2, 0, 1/2)` is the type-II order on another body diagonal (P213, 2026-11-30, 156 s on one
  D22 core).
