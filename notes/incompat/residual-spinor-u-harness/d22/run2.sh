#!/bin/bash
# After run.sh: a second sample of the iron pair, then the fast tests of the other
# files that mention the residual, at the newer tip (notes/incompat/residual-spinor-u.md).
until grep -q "^done" /l/ladovj1/review/respinu/run.out; do sleep 30; done
W=/l/ladovj1/w-respinu2
H=$W/notes/incompat/residual-spinor-u-harness
R=/l/ladovj1/review/respinu
export JAX_PLATFORMS=cpu PYTHONPATH=$W DEFUQUMAT_CACHE_DIR=/l/ladovj1/jaxcache
export DEFUQUMAT_QE_ROOT=/l/ladovj1/qe-7.5/qe-7.5
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $W || exit 1
git rev-parse HEAD
run() {
  systemd-run --user --scope --quiet -p MemoryMax=12G -p MemorySwapMax=0 \
    taskset -c 0-11 /l/ladovj1/venv/bin/python -u "$@"
}
for MODE in mixfix loopone newton; do
  echo "=== $MODE canted $(date +%T)"
  run $H/harness.py $MODE canted > $R/$MODE-canted.log 2>&1
  echo "exit $? $(date +%T)"
done
for B in o0 o1 o2 o3 o4 o5; do
  echo "=== tests $B $(date +%T)"
  run $H/rsu_tests.py $H/tests-$B.txt > $R/tests-$B.log 2>&1
  echo "exit $? $(date +%T)"
done
echo done
