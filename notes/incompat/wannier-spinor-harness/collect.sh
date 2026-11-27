#!/usr/bin/env bash
# collect.sh <out>: the result lines of every run of the record, in one log.
T=/tmp/claude-3291340/-u-40-ladovj1-data-Documents-programs-claude-defuqumat/3d37ee5e-fa47-493f-95ac-b3c315b9a589
W=$T/scratchpad/wsp
D=$W/data/wannier
{
  echo "# se: ours.py"
  grep -v 'py1\]\|warn\|return run' $T/tasks/b6vxfkned.output
  echo
  echo "# se: compare.py"
  grep -v 'py1\]' $T/tasks/bw9fwzukk.output
  for f in pt_ours pt_compare se_variants pt_variants se_cmp_mz se_cmp_nodown pt_cmp_scalarq \
           pt_cmp_nodown si_identity_shared si_identity_own si_identity_us si_identity_paw check3 \
           ptpaw_ours ptpaw_cmp ni_ours ni_cmp eigdiff_ni statecheck_ni statecheck_tilt; do
    echo
    echo "# $f.log"
    grep -v 'py1\]\|warnings.warn\|return run\|UserWarning' $W/$f.log
  done
  for d in se-soc pt-soc pt-paw-soc ni-soc; do
    for s in $D/$d/*.wout; do
      case $s in *pp.wout|*400.wout|*4000.wout) continue;; esac
      echo
      echo "# wannier90.x: $d/$(basename $s) (ours.wout: on our matrices; otherwise on pw2wannier90.x's)"
      grep -E 'Omega I|Omega D|Omega OD|Omega Total' $s | tail -4
    done
  done
  echo
  echo "# wannier90.x, Se on pw2wannier90.x's files at 4000 steps"
  grep -E 'Omega I|Omega Total' $D/se-soc/se.4000.wout | tail -2
  echo
  echo "# wannier90.x, Ni projected start (dis_num_iter = 0, num_iter = 0): ours (oe, with pw2wannier90.x's .eig) and pw2wannier90.x's (ref0)"
  grep -A20 'Initial State' $D/ni-soc/oe.wout | grep 'WF centre' | awk '{print $NF}' | tr '\n' ' '; echo
  grep -A20 'Initial State' $D/ni-soc/ref0/ni.wout | grep 'WF centre' | awk '{print $NF}' | tr '\n' ' '; echo
  grep 'Omega I' $D/ni-soc/oe.wout $D/ni-soc/ref0/ni.wout | sed "s|$D/||"
  echo
  echo "# wannier90.x, Pt and Ni initial states after the disentanglement (ref, then ours)"
  for d in pt-soc ni-soc; do
    for s in $D/$d/${d%%-*}.wout $D/$d/ours.wout; do
      echo "$d/$(basename $s):"
      grep -A20 'Initial State' $s | grep 'WF centre' | awk '{print $NF}' | tr '\n' ' '; echo
    done
  done
  echo
  echo "# pw.x Gamma eigenvalues of Ni, scf then nscf"
  for f in ni.scf.out ni.nscf.out; do
    awk '/k = 0.0000 0.0000 0.0000/{f=1; n=0; next} f&&NF>0&&$1!~/occupation/{for(i=1;i<=NF;i++){n++; printf "%s ", $i}; if(n>=22){print ""; f=0}}' $D/ni-soc/$f | tail -1
  done
} > "$1"
