#!/bin/bash
# OPTIONAL. Residual (Newton-Krylov) solver x spinor DFT+U, the one check of
# notes/incompat/residual-spinor-u.md that did not fit the workstation's budget:
# whether the second self-consistent solution of the nickel spiral with U = 4 eV
# (E = -351.99294 Ry, found by Newton from the atoms, 7.3 mRy below the mixing
# loop's) is a root to 1e-11 as the loop's own solution is. Everything the brief
# asked for ran locally; this only tightens one statement of the record.
# One task, the whole sequence of one cell, so that it is one run of about
# 15 to 25 min rather than four short ones (a Cascade Lake node at 8 threads
# ran about 3 times faster than this workstation's estimates, 2026-11-27 notes):
#   mixfix          the mixing loop to 1e-9 and F at its state (about 2 min here)
#   newton          Newton from the atoms, its state saved (959 s here)
#   mixtightnewton  the mixing loop continued from Newton's state to 1e-11
#   mixtight        the mixing loop continued from its own state to 1e-11 (116 s here)
#
# Not submitted by any tool here (CLAUDE.local.md): by hand, after `sbatch --test-only`.
#
#   sbatch --partition=batch-csl notes/incompat/residual-spinor-u-harness/triton.sbatch
#
# cpus 8, the session's cap. time: 2 h is a margin, not a measurement. mem: 8G is a
# margin (the runs stayed under 1.7 GB of RSS here).
#SBATCH --job-name=nc-respinu
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/work/ladovj1/calculations/incompat/residual-spinor-u/out/%j.out
#SBATCH --error=/scratch/work/ladovj1/calculations/incompat/residual-spinor-u/out/%j.err

WORK=/scratch/work/ladovj1/calculations/incompat/residual-spinor-u
REPO=${DEFUQUMAT_REPO:-/scratch/work/ladovj1/apps/defuqumat-respinu}
PY=/scratch/work/ladovj1/calculations/pypresso-gpu/venv/bin/python3
H=$REPO/notes/incompat/residual-spinor-u-harness
mkdir -p "$WORK/out" "$WORK/cache-cpu"
unset XLA_PYTHON_CLIENT_PREALLOCATE XLA_PYTHON_CLIENT_MEM_FRACTION \
      DEFUQUMAT_K_BATCH DEFUQUMAT_BAND_BATCH
export JAX_PLATFORMS=cpu PYTHONPATH="$REPO" DEFUQUMAT_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DEFUQUMAT_CACHE_DIR="$WORK/cache-cpu"

echo "=== node ==="; hostname; date
git -C "$REPO" rev-parse HEAD
cd "$REPO" || exit 1
for MODE in mixfix newton mixtightnewton mixtight; do
  echo "=== $MODE spiral ==="; date
  "$PY" -u "$H/harness.py" "$MODE" spiral
  echo "exit $?"
done
date
