#!/bin/bash
# The force and stress of a spin spiral under two k-point pools against one
# process, at the full cutoff of P193 (25/200 Ry), which does not fit two pools
# under the 4 GB cap of the workstation (2.1 to 2.4 GB a process measured there).
# Each task runs pools.py: one process (single pass), then two pools (walk) on
# localhost, DEFUQUMAT_THREADS=2 each.
#   0: ultrasoft + U atomic          (o2 chain, us+U)
#   1: PAW PBE + U ortho-atomic      (o2 chain, the Fe2S2 regime)
#   2: ultrasoft + U, the control: the pools' at_rows takes the up rows for both components
#
# Not submitted by any tool here (CLAUDE.local.md): by hand, after `sbatch --test-only`.
#
#   sbatch --partition=batch-csl --array=0-2 notes/incompat/spiral-at-rows-harness/triton.sbatch
#
# cpus   4: two pools of two threads.
# time   locally one process of us+U took 140 s with its walk at three chunk sizes;
#        the hour is a margin, not a measurement.
# mem    16G for three processes of at most 2.5 GB each, a margin.
#SBATCH --job-name=inc-spiral-rows
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/work/ladovj1/calculations/incompat/spiral-at-rows/out/%A_%a.out
#SBATCH --error=/scratch/work/ladovj1/calculations/incompat/spiral-at-rows/out/%A_%a.err

WORK=/scratch/work/ladovj1/calculations/incompat/spiral-at-rows
REPO=${DEFUQUMAT_REPO:-/scratch/work/ladovj1/apps/defumat-spiral-at-rows}
PY=/scratch/work/ladovj1/calculations/pypresso-gpu/venv/bin/python3
H=$REPO/notes/incompat/spiral-at-rows-harness
mkdir -p "$WORK/out" "$WORK/cache-cpu"
unset XLA_PYTHON_CLIENT_PREALLOCATE XLA_PYTHON_CLIENT_MEM_FRACTION \
      DEFUQUMAT_K_BATCH DEFUQUMAT_BAND_BATCH
export JAX_PLATFORMS=cpu PYTHONPATH="$REPO"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DEFUQUMAT_CACHE_DIR="$WORK/cache-cpu"

echo "=== node ==="; hostname; date
git -C "$REPO" rev-parse HEAD
cd "$REPO" || exit 1
case "$SLURM_ARRAY_TASK_ID" in
  0) "$PY" -u "$H/pools.py" us+U none 5 ;;
  1) "$PY" -u "$H/pools.py" paw-pbe+U-ortho none 5 ;;
  2) "$PY" -u "$H/pools.py" us+U up-for-down 5 ;;
esac
echo "exit $?"; date
