#!/bin/bash
# Residual (Newton-Krylov) solver x spinor DFT+U on Triton's CPUs: the checks of
# notes/incompat/residual-spinor-u.md that do not fit the workstation's 4 GB and
# few minutes. Each task runs the whole sequence of one cell, so that it is one
# task of 15 min or more rather than three short ones:
#   mixfix  (the mixing loop to 1e-9, F at its state with the complex and the
#            real-part packing), loopone (the loop's own F at that state),
#            newton  (run_scf with scf_solver='newton-krylov' against the saved state).
# Task 0: the nickel-iodine spiral with U = 4 eV on Ni-3d (I72's cell).
# Task 1: the iron pair with U = 4 eV on Fe-3d, both moments along (1, 1, 0)/sqrt(2).
#
# Not submitted by any tool here (CLAUDE.local.md): by hand, after `sbatch --test-only`.
#
#   sbatch --partition=batch-csl --array=0-1 notes/incompat/residual-spinor-u-harness/triton.sbatch
#
# cpus   8, the session's cap. time: Newton on the spiral took 672 s on one D22 core (I72's
#        verifier, wrong map); 3 h is a margin, not a measurement. mem: 8G is a margin.
#SBATCH --job-name=nc-respinu
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/work/ladovj1/calculations/incompat/residual-spinor-u/out/%A_%a.out
#SBATCH --error=/scratch/work/ladovj1/calculations/incompat/residual-spinor-u/out/%A_%a.err

WORK=/scratch/work/ladovj1/calculations/incompat/residual-spinor-u
REPO=${DEFUQUMAT_REPO:-/scratch/work/ladovj1/apps/defuqumat-respinu}
PY=/scratch/work/ladovj1/calculations/pypresso-gpu/venv/bin/python3
H=$REPO/notes/incompat/residual-spinor-u-harness
mkdir -p "$WORK/out" "$WORK/cache-cpu-$SLURM_ARRAY_TASK_ID"
unset XLA_PYTHON_CLIENT_PREALLOCATE XLA_PYTHON_CLIENT_MEM_FRACTION \
      DEFUQUMAT_K_BATCH DEFUQUMAT_BAND_BATCH
export JAX_PLATFORMS=cpu PYTHONPATH="$REPO" DEFUQUMAT_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DEFUQUMAT_CACHE_DIR="$WORK/cache-cpu-$SLURM_ARRAY_TASK_ID"

echo "=== node ==="; hostname; date
git -C "$REPO" rev-parse HEAD
cd "$REPO" || exit 1
case "$SLURM_ARRAY_TASK_ID" in
  0) CELL=spiral ;;
  1) CELL=canted ;;
esac
for MODE in mixfix loopone newton; do
  echo "=== $MODE $CELL ==="; date
  "$PY" -u "$H/harness.py" "$MODE" "$CELL"
  echo "exit $?"
done
date
