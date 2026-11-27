#!/usr/bin/env bash
# The last runs: the seeded finite differences, the iron rerun at 36 bands, the relaxation.
#   bash chain3.sh <step> [<step> ...]   (from the worktree root)
set -uo pipefail
export PY1_WAIT=${PY1_WAIT:-3000}
export PYTHONPATH=$(pwd)
export VERIFY_OUT=${VERIFY_OUT:?set VERIFY_OUT}
P=${PY1:?set PY1}
V=notes/incompat/spiral-forces-verify
for step in "$@"; do
  echo "=== $step $(date +%T)" >> $V/chain.log
  case $step in
    fd3s-stress)
      VERIFY_GEOMETRY=htri3 VERIFY_DEGAUSS=0.05 $P $V/fdnorm_seeded.py norm-atomic stress > $V/fd-htri3-seeded-norm-atomic-stress.log 2>&1 ;;
    fd3s-atomic-stress)
      VERIFY_GEOMETRY=htri3 VERIFY_DEGAUSS=0.05 $P $V/fdnorm_seeded.py atomic stress > $V/fd-htri3-seeded-atomic-stress.log 2>&1 ;;
    fd3s-force)
      VERIFY_GEOMETRY=htri3 VERIFY_DEGAUSS=0.05 $P $V/fdnorm_seeded.py norm-atomic force > $V/fd-htri3-seeded-norm-atomic-force.log 2>&1 ;;
    fe36)
      $P $V/videntity.py fe-us fe atomic force,stress > $V/fe-us-atomic.log 2>&1
      $P $V/videntity.py fe-us fe atomic ctl-wfcu,ctl-aug > $V/fe-us-atomic-ctl.log 2>&1 ;;
    relax)
      $P $V/relax.py > $V/relax.log 2>&1 ;;
    *) echo "unknown step $step" >> $V/chain.log ;;
  esac
  echo "--- $step finished $(date +%T)" >> $V/chain.log
done
