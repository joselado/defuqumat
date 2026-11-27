#!/usr/bin/env bash
# The fix round's identity runs (2026-11-27), one python at a time through py1.sh, from the
# worktree root:   PY1=<py1.sh> VERIFY_OUT=<dir> bash fixchain.sh <step> [<step> ...]
# Each regime is the verifier's triclinic three-oxygen cell at q = b3/3 (vcells.py "tri"),
# measured by the verifier's videntity.py; force, stress and each control are separate
# processes, the SCF state shared through $VERIFY_OUT.
set -uo pipefail
export PY1_WAIT=${PY1_WAIT:-3000}
export PYTHONPATH=$(pwd)
export VERIFY_OUT=${VERIFY_OUT:?set VERIFY_OUT}
export DEFUQUMAT_QE_ROOT=/u/40/ladovj1/data/Documents/programs/claude/defuqumat/quantum_espresso/qe-7.5-ReleasePack/qe-7.5
P=${PY1:?set PY1}
V=notes/incompat/spiral-forces-verify/videntity.py
L=notes/incompat/spiral-forces-fix
# step -> "dataset kind controls"
declare -A CASE=(
  [rel-u]="us-rel atomic ctl-wfcu,ctl-aug"
  [paw-uj]="paw atomic+J ctl-wfcu,ctl-aug"
  [us-orthoj]="us ortho-atomic+J ctl-wfcu,ctl-aug"
  [pbe-kubler]="us-pbe-kubler none ctl-aug"
)
for item in "$@"; do
  step=${item%%:*}
  stage=${item#*:}
  read -r dataset kind controls <<< "${CASE[$step]}"
  [ "$stage" = ctl ] && stage=$controls
  # The ultrasoft PBE spiral on the two-oxygen chain converged at beta 0.1 and not at 0.3
  # (spiral-forces.md); the identity is at one input either way.
  beta=0.3
  [ "$step" = pbe-kubler ] && beta=0.1
  echo "=== $step $stage beta $beta $(date +%T)" >> $L/fixchain.log
  VERIFY_BETA=$beta $P $V "$dataset" tri "$kind" "$stage" > "$L/$step-${stage//,/-}.log" 2>&1
  echo "--- $step $stage rc=$? $(date +%T)" >> $L/fixchain.log
done
