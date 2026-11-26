#!/bin/bash
# The I10/I11 checks that need several self-consistent strained cells, on Triton's CPUs.
# Task 0: trigonal Se with spin-orbit coupling, C_ijkl from one jvp at soc_scale 1 and 0
#         (the control), and the self-consistent energy at five strains for the
#         five-point second difference; then the comparison.
# Task 1: triplet O2, drho under the xz shear (0,2) against a central difference, with
#         occupied_block on and off (the control).
# Task 2: triplet O2, the axial strain (2,2), with occupied_block on.
#
# Not submitted by any tool here (CLAUDE.local.md): by hand, after `sbatch --test-only`.
#
#   sbatch --partition=batch-csl --array=0-2 notes/incompat/I11-harness/triton.sbatch
#
# cpus   4: three-atom Se and one O2 at one k-point, where threads buy little.
# time   not measured on Triton; each arm is minutes on the workstation, the Se task
#        seven runs in a row. 4 h is a margin.
# mem    the workstation ran the silicon arms under a 4 GB cap; 16G is a margin.
#SBATCH --job-name=inc-I11
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/work/ladovj1/calculations/incompat/I11/out/%A_%a.out
#SBATCH --error=/scratch/work/ladovj1/calculations/incompat/I11/out/%A_%a.err

WORK=/scratch/work/ladovj1/calculations/incompat/I11
REPO=${DEFUQUMAT_REPO:-/scratch/work/ladovj1/apps/defuqumat-I11}
PY=/scratch/work/ladovj1/calculations/pypresso-gpu/venv/bin/python3
H=$REPO/notes/incompat/I11-harness
mkdir -p "$WORK/out" "$WORK/npz" "$WORK/cache-cpu"
unset XLA_PYTHON_CLIENT_PREALLOCATE XLA_PYTHON_CLIENT_MEM_FRACTION \
      DEFUQUMAT_K_BATCH DEFUQUMAT_BAND_BATCH
export JAX_PLATFORMS=cpu PYTHONPATH="$REPO" DEFUQUMAT_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DEFUQUMAT_CACHE_DIR="$WORK/cache-cpu" I11_OUT="$WORK/npz"

echo "=== node ==="; hostname; date
git -C "$REPO" rev-parse HEAD
cd "$REPO" || exit 1
case "$SLURM_ARRAY_TASK_ID" in
  0) for arm in "jvp" "jvp0" "fd 0" "fd -2" "fd -1" "fd 1" "fd 2"; do
       "$PY" -u "$H/harness.py" se $arm || echo "se $arm failed: $?"
     done
     "$PY" -u "$H/harness.py" compare ;;
  1) "$PY" -u "$H/harness.py" o2 0,2 on
     "$PY" -u "$H/harness.py" o2 0,2 off ;;
  2) "$PY" -u "$H/harness.py" o2 2,2 on ;;
esac
echo "exit $?"; date
