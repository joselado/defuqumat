#!/usr/bin/env bash
# The second batch of P203 harness runs on this workstation. Usage: runmore.sh <worktree>
set -u
W=$(cd "$1" && pwd)
H=$W/notes/incompat/pdos-spiral-soc-harness
PY=${PY1:-/u/40/ladovj1/data/Documents/programs/claude/defuqumat/tools/local/py1.sh}
export PYTHONPATH=$W PY1_WAIT=3000
"$PY" "$H/identities.py" "$W" nii o2-usrel 2>&1 | grep -v Warning > "$H/relativistic-o2-usrel.log"
for c in zigzag helix zigzag60; do
  "$PY" "$H/tetrahedra.py" "$W" "$c" 2>&1 | grep -v Warning > "$H/tetrahedra-$c.log"
done
"$PY" "$H/identities.py" "$W" supercell o2-us 2>&1 | grep -v Warning > "$H/supercell-o2-us.log"
echo ALLDONE
