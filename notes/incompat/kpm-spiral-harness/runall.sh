#!/usr/bin/env bash
# The probes of notes/incompat/kpm-spiral.md, one after another through tools/local/py1.sh.
# Usage: runall.sh <worktree>. No SCF; each run is under two minutes except the wedge (about 8 min).
set -u
W=$(cd "$1" && pwd)
H=$W/notes/incompat/kpm-spiral-harness
PY=${PY1:-/u/40/ladovj1/data/Documents/programs/claude/defuqumat/tools/local/py1.sh}
export PYTHONPATH=$W PY1_WAIT=1800
for c in h2 si2; do
  "$PY" "$H/probe_guard.py" "$W" "$c" 2>&1 | grep -v Warning > "$H/probe_guard-$c.log"
  "$PY" "$H/probe_supercell.py" "$W" "$c" 16 2>&1 | grep -v Warning > "$H/probe_supercell-$c.log"
done
for m in zero augmented axis wedge; do
  "$PY" "$H/probe_regimes.py" "$W" "$m" 2>&1 | grep -v Warning > "$H/probe_regimes-$m.log"
done
for m in hubbard sign pdos_supercell nii; do
  "$PY" "$H/probe_extra.py" "$W" "$m" 2>&1 | grep -v Warning > "$H/probe_extra-$m.log"
done
"$PY" "$H/probe_fixed.py" "$W" 2>&1 | grep -v Warning > "$H/probe_fixed.log"
echo ALLDONE
