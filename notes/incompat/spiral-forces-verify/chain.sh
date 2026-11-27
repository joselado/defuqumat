#!/usr/bin/env bash
# The verifier's runs, one python at a time through py1.sh, in order (run from the worktree root).
#   bash chain.sh <step> [<step> ...]
set -uo pipefail
export PY1_WAIT=${PY1_WAIT:-3000}
export PYTHONPATH=$(pwd)
export VERIFY_OUT=${VERIFY_OUT:?set VERIFY_OUT}
export DEFUQUMAT_QE_ROOT=/u/40/ladovj1/data/Documents/programs/claude/defuqumat/quantum_espresso/qe-7.5-ReleasePack/qe-7.5
P=${PY1:?set PY1}
V=notes/incompat/spiral-forces-verify
for step in "$@"; do
  echo "=== $step $(date +%T)" >> $V/chain.log
  case $step in
    qcart)
      git apply -p1 $V/qcart.patch || { echo "qcart patch does not apply" >> $V/chain.log; continue; }
      VERIFY_Q_CARTESIAN=1 $P $V/videntity.py us tri none stress-alt > $V/tri-us-none-qcart.log 2>&1
      git apply -R -p1 $V/qcart.patch
      git diff --quiet -- defuqumat || { echo "TREE NOT CLEAN after qcart" >> $V/chain.log; exit 1; } ;;
    tri-us-u)
      $P $V/videntity.py us tri ortho-atomic force,stress > $V/tri-us-ortho.log 2>&1
      $P $V/videntity.py us tri ortho-atomic ctl-wfcu > $V/tri-us-ortho-ctl.log 2>&1 ;;
    tri-paw)
      $P $V/videntity.py paw tri none force,stress > $V/tri-paw-none.log 2>&1
      $P $V/videntity.py paw tri none ctl-aug > $V/tri-paw-none-ctl.log 2>&1 ;;
    tri-paw-ctl)
      $P $V/videntity.py paw tri none ctl-aug > $V/tri-paw-none-ctl.log 2>&1 ;;
    scan-fe-as)
      $P $V/gridscan.py fe-us fe 5.2 6.2 0.05 > $V/gridscan-fe.log 2>&1
      $P $V/gridscan.py as-paw as 9.4 10.6 0.05 > $V/gridscan-as.log 2>&1 ;;
    fe-scf)
      $P $V/videntity.py fe-us fe atomic scf > $V/fe-us-atomic-scf.log 2>&1 ;;
    as-scf)
      VERIFY_MAXITER=120 $P $V/videntity.py as-paw as none scf > $V/as-paw-none-scf.log 2>&1 ;;
    fe-us-u)
      $P $V/videntity.py fe-us fe atomic force,stress > $V/fe-us-atomic.log 2>&1
      $P $V/videntity.py fe-us fe atomic ctl-wfcu > $V/fe-us-atomic-ctl.log 2>&1 ;;
    as-paw)
      VERIFY_MAXITER=120 $P $V/videntity.py as-paw as none force,stress > $V/as-paw-none.log 2>&1
      $P $V/videntity.py as-paw as none ctl-aug > $V/as-paw-none-ctl.log 2>&1 ;;
    si-scf)
      $P $V/videntity.py si-paw si atomic scf > $V/si-paw-atomic-scf.log 2>&1 ;;
    si-paw-u)
      $P $V/videntity.py si-paw si atomic force,stress > $V/si-paw-atomic.log 2>&1
      $P $V/videntity.py si-paw si atomic ctl-wfcu,ctl-aug > $V/si-paw-atomic-ctl.log 2>&1 ;;
    si-us)
      $P $V/videntity.py si-us si none force,stress > $V/si-us-none.log 2>&1 ;;
    fd-force)
      $P $V/fdnorm.py norm-atomic force > $V/fd-htri-norm-atomic-force.log 2>&1 ;;
    fd-stress)
      $P $V/fdnorm.py norm-atomic stress > $V/fd-htri-norm-atomic-stress.log 2>&1 ;;
    fd-control)
      $P $V/fdnorm.py norm-atomic control > $V/fd-htri-norm-atomic-control.log 2>&1 ;;
    fd-atomic-stress)
      $P $V/fdnorm.py atomic stress > $V/fd-htri-atomic-stress.log 2>&1 ;;
    fd2-stress)
      VERIFY_GEOMETRY=htri2 $P $V/fdnorm.py norm-atomic stress > $V/fd-htri2-norm-atomic-stress.log 2>&1 ;;
    fd2-control)
      VERIFY_GEOMETRY=htri2 $P $V/fdnorm.py norm-atomic control > $V/fd-htri2-norm-atomic-control.log 2>&1 ;;
    fd2-force)
      VERIFY_GEOMETRY=htri2 $P $V/fdnorm.py norm-atomic force > $V/fd-htri2-norm-atomic-force.log 2>&1 ;;
    fd2-atomic-stress)
      VERIFY_GEOMETRY=htri2 $P $V/fdnorm.py atomic stress > $V/fd-htri2-atomic-stress.log 2>&1 ;;
    relax)
      $P $V/relax.py > $V/relax.log 2>&1 ;;
    *) echo "unknown step $step" >> $V/chain.log ;;
  esac
  echo "--- $step finished $(date +%T)" >> $V/chain.log
done
