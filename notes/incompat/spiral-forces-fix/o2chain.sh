#!/usr/bin/env bash
# The three newly measured regimes with U on the implementer's two-oxygen chain at q = b3/4
# (spiral-forces-harness/identity.py, the tree's guards), the cell of the slow test
# tests/regression/test_spiral_forces_augmented.py, so that its new cases have a number on
# their own cell. From the worktree root:   PY1=<py1.sh> SPIRAL_FORCES_OUT=<dir> bash o2chain.sh
set -uo pipefail
export PY1_WAIT=${PY1_WAIT:-3000}
export PYTHONPATH=$(pwd)
export SPIRAL_FORCES_OUT=${SPIRAL_FORCES_OUT:?set SPIRAL_FORCES_OUT}
export SPIRAL_FORCES_GUARDS=tree
export DEFUQUMAT_QE_ROOT=/u/40/ladovj1/data/Documents/programs/claude/defuqumat/quantum_espresso/qe-7.5-ReleasePack/qe-7.5
P=${PY1:?set PY1}
H=notes/incompat/spiral-forces-harness/identity.py
L=notes/incompat/spiral-forces-fix
for case in "paw atomic+J" "us ortho-atomic+J" "us-rel atomic"; do
  read -r dataset kind <<< "$case"
  echo "=== o2 $dataset $kind $(date +%T)" >> $L/fixchain.log
  $P $H "$dataset" "$kind" force,stress > "$L/o2-$dataset-$kind.log" 2>&1
  echo "--- o2 $dataset $kind rc=$? $(date +%T)" >> $L/fixchain.log
done
