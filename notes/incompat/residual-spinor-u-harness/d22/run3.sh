#!/bin/bash
W=/l/ladovj1/w-respinu
H=$W/notes/incompat/residual-spinor-u-harness
export JAX_PLATFORMS=cpu PYTHONPATH=$W DEFUQUMAT_CACHE_DIR=/l/ladovj1/jaxcache
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $W || exit 1
echo "=== newtonnear spiral $(date +%T)"
systemd-run --user --scope --quiet -p MemoryMax=12G -p MemorySwapMax=0 \
  taskset -c 0-11 /l/ladovj1/venv/bin/python -u $H/harness.py newtonnear spiral \
  > /l/ladovj1/review/respinu/newtonnear-spiral.log 2>&1
echo "exit $? $(date +%T)"
echo done
