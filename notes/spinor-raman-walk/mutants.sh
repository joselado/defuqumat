#!/bin/bash
# Each mutation, the pass test, and the file restored from the commit.
W=${W:-$(git rev-parse --show-toplevel)}
S=$(dirname "$0")
cd $W
for m in pull-collinear shared-qq-transposed shared-dvan-transposed mixed-removed mixed-transposed mixed-scalar; do
    echo "=== $m"
    python3 $S/mutate.py $W $m
    PY1_WAIT=900 /u/40/ladovj1/data/Documents/programs/claude/defuqumat/tools/local/py1.sh -m pytest -q -p no:cacheprovider tests/unit/test_spinor_walked_phonon_passes.py 2>&1 | grep -E "^(FAILED|ERROR|E  |[0-9]+ (passed|failed))|Error|assert" | head -8
    git checkout -- defuqumat/response/chunked_phonon.py defuqumat/response/chunked.py
done
git status --short
