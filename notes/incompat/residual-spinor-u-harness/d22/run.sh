#!/bin/bash
# The second solution of the nickel spiral with U = 4 eV, tightened (notes/incompat/residual-spinor-u.md).
W=/l/ladovj1/w-respinu
H=$W/notes/incompat/residual-spinor-u-harness
export JAX_PLATFORMS=cpu PYTHONPATH=$W DEFUQUMAT_CACHE_DIR=/l/ladovj1/jaxcache
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $W || exit 1
git rev-parse HEAD
for MODE in mixfix newton mixtightnewton mixtight; do
  echo "=== $MODE spiral $(date +%T)"
  systemd-run --user --scope --quiet -p MemoryMax=12G -p MemorySwapMax=0 \
    taskset -c 0-11 /l/ladovj1/venv/bin/python -u $H/harness.py $MODE spiral \
    > /l/ladovj1/review/respinu/$MODE-spiral.log 2>&1
  echo "exit $? $(date +%T)"
done
echo done
