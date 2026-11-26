#!/bin/bash
# I3 debug on Triton's CPUs: the on-site force constant of bismuthene, DFPT
# against a central difference of the forces (notes/incompat/I3-debug/harness.py).
#
#   task 0  soc      dfpt  tr2 = 1e-16, 1e-18, 1e-20 (the record's cell)
#   task 1  soc      fd    atom 0 along z, h = 0.01 then 0.005, forces and energy
#   task 2  scalar   dfpt  the same cell, scalar Bi file, nspin = 1 (the control)
#   task 3  scalar   fd
#   task 4  soc-lda  dfpt  the soc cell with input_dft = 'PZ' (OPEN.md XXVIII.2)
#   task 5  soc-lda  fd
#
# Not submitted by any tool here (CLAUDE.local.md): by hand, after `sbatch --test-only`.
#
#   sbatch --partition=batch-csl --array=0-5 notes/incompat/I3-debug/triton.sbatch
#
# Sizes: see notes/incompat/I3-debug/README-sizes in the agent's report; the time
# asked is a margin over the smoke-run extrapolation, the unknown being the
# number of loop passes at tr2 = 1e-20.
#SBATCH --job-name=inc-I3dbg
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/work/ladovj1/calculations/incompat/I3-debug/out/%A_%a.out
#SBATCH --error=/scratch/work/ladovj1/calculations/incompat/I3-debug/out/%A_%a.err

WORK=/scratch/work/ladovj1/calculations/incompat/I3-debug
REPO=${DEFUQUMAT_REPO:-/scratch/work/ladovj1/apps/defuqumat-I3}
PY=/scratch/work/ladovj1/calculations/pypresso-gpu/venv/bin/python3
H=$REPO/notes/incompat/I3-debug/harness.py
mkdir -p "$WORK/out" "$WORK/cache-cpu"
unset XLA_PYTHON_CLIENT_PREALLOCATE XLA_PYTHON_CLIENT_MEM_FRACTION \
      DEFUQUMAT_K_BATCH DEFUQUMAT_BAND_BATCH DEFUQUMAT_POOLS
export JAX_PLATFORMS=cpu PYTHONPATH="$REPO" DEFUQUMAT_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DEFUQUMAT_CACHE_DIR="$WORK/cache-cpu"

echo "=== node ==="; hostname; date; lscpu | grep "Model name"
git -C "$REPO" rev-parse HEAD
cd "$REPO" || exit 1
J="$WORK/out/${SLURM_ARRAY_JOB_ID}"
case "$SLURM_ARRAY_TASK_ID" in
  0) "$PY" -u "$H" soc dfpt "$J-soc-dfpt.json" ;;
  1) "$PY" -u "$H" soc fd "$J-soc-fd.json" ;;
  2) "$PY" -u "$H" scalar dfpt "$J-scalar-dfpt.json" ;;
  3) "$PY" -u "$H" scalar fd "$J-scalar-fd.json" ;;
  4) "$PY" -u "$H" soc-lda dfpt "$J-soc-lda-dfpt.json" ;;
  5) "$PY" -u "$H" soc-lda fd "$J-soc-lda-fd.json" ;;
esac
echo "exit $?"; date
