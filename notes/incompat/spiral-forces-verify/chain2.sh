#!/usr/bin/env bash
# The later runs (chain.sh must not be edited while it runs). From the worktree root:
#   bash chain2.sh <step> [<step> ...]
set -uo pipefail
export PY1_WAIT=${PY1_WAIT:-3000}
export PYTHONPATH=$(pwd)
export VERIFY_OUT=${VERIFY_OUT:?set VERIFY_OUT}
P=${PY1:?set PY1}
V=notes/incompat/spiral-forces-verify
for step in "$@"; do
  echo "=== $step $(date +%T)" >> $V/chain.log
  case $step in
    fd3-stress)
      VERIFY_GEOMETRY=htri3 VERIFY_DEGAUSS=0.05 $P $V/fdnorm.py norm-atomic stress > $V/fd-htri3-norm-atomic-stress.log 2>&1 ;;
    fd3-control)
      VERIFY_GEOMETRY=htri3 VERIFY_DEGAUSS=0.05 $P $V/fdnorm.py norm-atomic control > $V/fd-htri3-norm-atomic-control.log 2>&1 ;;
    fd3-force)
      VERIFY_GEOMETRY=htri3 VERIFY_DEGAUSS=0.05 $P $V/fdnorm.py norm-atomic force > $V/fd-htri3-norm-atomic-force.log 2>&1 ;;
    fe-us-u)
      $P $V/videntity.py fe-us fe atomic force,stress > $V/fe-us-atomic.log 2>&1
      $P $V/videntity.py fe-us fe atomic ctl-wfcu,ctl-aug > $V/fe-us-atomic-ctl.log 2>&1 ;;
    as-scf2)
      VERIFY_DEGAUSS=0.02 VERIFY_MAXITER=150 $P $V/videntity.py as-paw as none scf > $V/as-paw-none-d002-scf.log 2>&1 ;;
    as-paw)
      VERIFY_DEGAUSS=0.02 $P $V/videntity.py as-paw as none force,stress > $V/as-paw-none.log 2>&1
      VERIFY_DEGAUSS=0.02 $P $V/videntity.py as-paw as none ctl-aug > $V/as-paw-none-ctl.log 2>&1 ;;
    *) echo "unknown step $step" >> $V/chain.log ;;
  esac
  echo "--- $step finished $(date +%T)" >> $V/chain.log
done
