#!/usr/bin/env bash
# Mutation runner: each line of the spec file is name|file|pattern|replacement (literal).
# Usage: bash mutate.sh <spec> <log>
W=/u/40/ladovj1/data/Documents/programs/claude/defuqumat/.claude/worktrees/agent-abb34a6519e90a5e2
S=/tmp/claude-3291340/-u-40-ladovj1-data-Documents-programs-claude-defuqumat/3d37ee5e-fa47-493f-95ac-b3c315b9a589/scratchpad
M=$S/strainver/mutree
export DEFUQUMAT_QE_ROOT=/u/40/ladovj1/data/Documents/programs/claude/defuqumat/quantum_espresso/qe-7.5-ReleasePack/qe-7.5
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PY1_WAIT=3000
FILES="tests/unit/test_zz_where.py tests/unit/test_strain_occupied_block.py tests/regression/test_strain_spin.py tests/regression/test_lsda_response.py tests/unit/test_sibling_refusals.py tests/unit/test_elastic_augmented.py tests/unit/test_facade_documentation.py tests/regression/test_spinor_response.py tests/unit/test_calculator.py tests/regression/test_streamed_strain.py tests/regression/test_electrostriction.py tests/regression/test_elastic_one_trace.py"
spec=$1; log=$2
while IFS='|' read -r name file pat rep; do
  [ -z "$name" ] && continue
  case "$name" in \#*) continue;; esac
  cp $W/$file $M/$file
  if [ "$name" != "none" ]; then
    PAT="$pat" REP="$rep" perl -pi -e 's/\Q$ENV{PAT}\E/$ENV{REP}/' $M/$file
    if cmp -s $W/$file $M/$file; then echo "$(date +%T) $name: NOT APPLIED" >> $log; continue; fi
  fi
  out=$S/strainver/mut-$name.out
  for attempt in 1 2 3; do
    ( cd $M && $S/py1.sh -m pytest -m 'not slow' -q -rfEs -p no:cacheprovider --tb=line $FILES ) > $out 2>&1
    rc=$?
    [ $rc -ne 75 ] && break
  done
  cp $W/$file $M/$file
  echo "$(date +%T) $name: rc=$rc $(tail -1 $out)" >> $log
  grep -E "^(FAILED|ERROR)|Error:|assert" $out | head -4 | sed 's/^/    /' >> $log
done < $spec
echo "$(date +%T) done" >> $log
