#!/usr/bin/env bash
# Mutation runner of the fix round (the verifier's notes/incompat/I11-ver/mutate.sh, pointed at
# this worktree). Each line of the spec is name|file|pattern|replacement (literal, first match).
# The mutant tree is a clean copy of HEAD (git archive), so the committed tests are the ones run.
# Usage, from the worktree root: bash notes/incompat/I11-fix/mutate.sh <spec> <log>
W=$(pwd)
S=/tmp/claude-3291340/-u-40-ladovj1-data-Documents-programs-claude-defuqumat/3d37ee5e-fa47-493f-95ac-b3c315b9a589/scratchpad
M=$S/strainfix/mutree
rm -rf $M && mkdir -p $M && git archive HEAD | tar -x -C $M
export DEFUQUMAT_QE_ROOT=/u/40/ladovj1/data/Documents/programs/claude/defuqumat/quantum_espresso/qe-7.5-ReleasePack/qe-7.5
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PY1_WAIT=3000
FILES="tests/regression/test_strain_spin.py tests/unit/test_strain_occupied_block.py tests/unit/test_elastic_augmented.py tests/regression/test_lsda_response.py tests/unit/test_sibling_refusals.py"
spec=$1; log=$2
echo "$(date +%T) tree from $(git rev-parse --short HEAD)" >> $log
while IFS='|' read -r name file pat rep; do
  [ -z "$name" ] && continue
  case "$name" in \#*) continue;; esac
  cp $W/$file $M/$file
  if [ "$name" != "none" ]; then
    PAT="$pat" REP="$rep" perl -pi -e 's/\Q$ENV{PAT}\E/$ENV{REP}/' $M/$file
    if cmp -s $W/$file $M/$file; then echo "$(date +%T) $name: NOT APPLIED" >> $log; continue; fi
  fi
  out=$S/strainfix/mut-$name.out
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
