#!/usr/bin/env bash
# The fix round's later runs (fixchain.sh must not be edited while it runs), from the worktree root:
#   PY1=<py1.sh> VERIFY_OUT=<dir> bash fixchain2.sh <step:stage> ...
# pbe-kubler-tex: the PBE 'kubler' spiral against a supercell whose starting moments follow the
# turned texture (VERIFY_TEXTURE=1), so that it takes |m| as the spiral does instead of the sign
# of m along the fixed axis of all-parallel starting moments (pw.x's lsign).
set -uo pipefail
export PY1_WAIT=${PY1_WAIT:-3000}
export PYTHONPATH=$(pwd)
export VERIFY_OUT=${VERIFY_OUT:?set VERIFY_OUT}
export DEFUQUMAT_QE_ROOT=/u/40/ladovj1/data/Documents/programs/claude/defuqumat/quantum_espresso/qe-7.5-ReleasePack/qe-7.5
P=${PY1:?set PY1}
V=notes/incompat/spiral-forces-verify/videntity.py
L=notes/incompat/spiral-forces-fix
for item in "$@"; do
  step=${item%%:*}
  stage=${item#*:}
  case $step in
    pbe-kubler-tex) dataset=us-pbe-kubler; kind=none; tex=1; beta=0.1
                    [ "$stage" = ctl ] && stage=ctl-aug ;;
    *) echo "unknown step $step" >> $L/fixchain.log; continue ;;
  esac
  echo "=== $step $stage beta $beta texture $tex $(date +%T)" >> $L/fixchain.log
  VERIFY_TEXTURE=$tex VERIFY_BETA=$beta $P $V "$dataset" tri "$kind" "$stage" \
      > "$L/$step-${stage//,/-}.log" 2>&1
  echo "--- $step $stage rc=$? $(date +%T)" >> $L/fixchain.log
done
