# P185 scripts, as run on 2026-11-25 and 26

The scratch scripts behind the numbers of `PLAN.md` P185, kept as they were run (paths inside
them point at the session scratchpad and need editing to rerun). The numbers themselves are in
the P185 table; this folder is so that each can be rerun.

- `rutile-*.in`: the toy cells, flip and no flip, NC (`h`), DFT+U on H 1s (`hu`), PAW and
  ultrasoft O (`o-paw`, `o-us`, `o-pawu`), each with its `nosym` control where one was run.
- `run3.py` to `run10.py`: the SCF comparisons (flip against `nosym`, against no flip, the PAW,
  ultrasoft and DFT+U arms, the control arms with each swap removed).
- `relax.py`: `get_relax` with and without the flip.
- `timing.py`: the single-core pair against `pw.x` (`PERFORMANCE.md`).
- `pdos_hole.py`: `run_pdos` called directly on the flipped group, which found the hole the
  entry-point guards close (11.1 of 20.3 states/Ry).
- `map_entries.py`: the map from refused facade methods to the entry points that got the guard.
