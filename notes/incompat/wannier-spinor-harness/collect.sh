#!/usr/bin/env bash
# collect.sh <out>: the result lines of every run of the record, in one log.
T=/tmp/claude-3291340/-u-40-ladovj1-data-Documents-programs-claude-defuqumat/3d37ee5e-fa47-493f-95ac-b3c315b9a589
W=$T/scratchpad/wsp
{
  echo "# se: ours.py"
  grep -v 'py1\]\|warn\|return run' $T/tasks/b6vxfkned.output
  echo
  echo "# se: compare.py"
  grep -v 'py1\]' $T/tasks/bw9fwzukk.output
  for f in pt_ours pt_compare se_variants pt_variants se_cmp_mz se_cmp_nodown pt_cmp_scalarq \
           pt_cmp_nodown si_identity_shared si_identity_own check3 ptpaw_ours ptpaw_cmp ni_ours ni_cmp; do
    echo
    echo "# $f.log"
    grep -v 'py1\]\|warnings.warn\|return run\|UserWarning' $W/$f.log
  done
  for d in se-soc pt-soc pt-paw-soc ni-soc; do
    echo
    echo "# wannier90.x on pw2wannier90.x's files, $d"
    grep -E 'Omega I|Omega D|Omega OD|Omega Total' $W/data/wannier/$d/*.wout | grep -v 'pp.wout\|400.wout\|4000.wout' | tail -8
  done
} > "$1"
