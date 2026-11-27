#!/usr/bin/env bash
# The P203 harness runs that fit this workstation's 4 GB cap, one after another
# through tools/local/py1.sh. Usage: runall.sh <worktree>
set -u
W=$(cd "$1" && pwd)
H=$W/notes/incompat/pdos-spiral-soc-harness
PY=${PY1:-/u/40/ladovj1/data/Documents/programs/claude/defuqumat/tools/local/py1.sh}
export PYTHONPATH=$W PY1_WAIT=3000
for c in zigzag60 fcc-si helix; do
  "$PY" "$H/identities.py" "$W" wedge "$c" 2>&1 | grep -v Warning > "$H/wedge-$c.log"
done
for c in h2 o2-us o2-paw o2-usrel; do
  "$PY" "$H/identities.py" "$W" supercell "$c" 2>&1 | grep -v Warning > "$H/supercell-$c.log"
done
"$PY" "$H/identities.py" "$W" grid 2>&1 | grep -v Warning > "$H/grid.log"
echo ALLDONE
