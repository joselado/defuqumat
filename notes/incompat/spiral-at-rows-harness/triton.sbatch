#!/bin/bash
# The force and stress of a spin spiral under two k-point pools against one
# process, on the regime of P187's project (PAW PBE + U ortho-atomic) at the full
# cutoff of P193 (25/200 Ry). One process of it peaked at 3.5 GB on the
# workstation, so two pools do not fit its 4 GB cap; the ultrasoft + U cell ran
# there at 20/120 Ry (us+U-small-pools.log). One job, three runs in sequence
# (an estimate of 12 to 20 minutes in all, from the local timings below; it may
# finish under the 15-minute floor), each by pools.py: one process (single pass),
# then two pools (walk) on localhost, DEFUQUMAT_THREADS=2 each.
#   paw-pbe+U-ortho              the identity
#   paw-pbe+U-ortho up-for-down  the control: the pools' at_rows takes the up rows for both components
#   us+U                         ultrasoft + U atomic at 25/200 Ry
#
# Not submitted by any tool here (CLAUDE.local.md): by hand, after `sbatch --test-only`.
#
#   sbatch --partition=batch-csl notes/incompat/spiral-at-rows-harness/triton.sbatch
#
# cpus   4: two pools of two threads.
# time   locally one PAW + U process took 242 s with its walk at three chunk sizes,
#        and the ultrasoft + U pools 198 s in all at 20/120 Ry; the hour is a margin.
# mem    16G: two pools of about 3.5 GB each, a margin.
#SBATCH --job-name=inc-spiral-rows
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/work/ladovj1/calculations/incompat/spiral-at-rows/out/%j.out
#SBATCH --error=/scratch/work/ladovj1/calculations/incompat/spiral-at-rows/out/%j.err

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
"$PY" -u "$H/runall.py" pools:paw-pbe+U-ortho pools:paw-pbe+U-ortho:up-for-down pools:us+U
status=$?
cp "$H"/*-pools.log "$WORK/out/"
echo "exit $status"; date
