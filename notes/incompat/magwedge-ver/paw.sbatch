#!/bin/bash
# The verifier's PAW check of branch nc/magwedge (notes/incompat/magwedge-ver/paw.py):
# the optical conductivity with its Hall part on the magnetic wedge of tetragonal Ni,
# Ni.rel-pbe-spn-kjpaw_psl.1.0.0 (PAW, fully relativistic), 75/480 Ry, unshifted 4x4x3,
# against the whole grid. One job, two runs in sequence (the user's rule of 2026-11-21: no
# job under about 30 min): the moment along z (4/mm'm', where dropping the anti-unitary
# half is a null control), then along [110] (m'm'm, where it is not).
#
# Not submitted by any tool here (CLAUDE.local.md): by hand, after `sbatch --test-only`.
#
#   sbatch --partition=batch-csl notes/incompat/magwedge-ver/paw.sbatch
#
# cpus   8, the session's limit.
# time   the smoke run on the workstation (paw-smoke.log: [110], 40/320 Ry, 3x3x2, 4 threads)
#        took 209 s: SCF 90 s, frequency route 31 + 37 s, curvature 17 + 29 s. At 75/480 the
#        plane waves grow 2.6x and the dense grid 1.8x, and 4x4x3 has 2.7x the points, so
#        about 15 to 25 min per direction and 30 to 50 min for the job. 3 h is the margin.
# mem    one atom; 16G is a margin, not a measurement.
#SBATCH --job-name=magwedge-paw
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/work/ladovj1/calculations/incompat/magwedge-ver/out/%j.out
#SBATCH --error=/scratch/work/ladovj1/calculations/incompat/magwedge-ver/out/%j.err

WORK=/scratch/work/ladovj1/calculations/incompat/magwedge-ver
REPO=${DEFUQUMAT_REPO:-/scratch/work/ladovj1/apps/defuqumat-magwedge}
PY=/scratch/work/ladovj1/calculations/pypresso-gpu/venv/bin/python3
mkdir -p "$WORK/out" "$WORK/cache-cpu"
unset XLA_PYTHON_CLIENT_PREALLOCATE XLA_PYTHON_CLIENT_MEM_FRACTION \
      DEFUQUMAT_K_BATCH DEFUQUMAT_BAND_BATCH
export JAX_PLATFORMS=cpu PYTHONPATH="$REPO" DEFUQUMAT_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DEFUQUMAT_CACHE_DIR="$WORK/cache-cpu"

echo "=== node ==="; hostname; date
git -C "$REPO" rev-parse HEAD
cd "$WORK" || exit 1
for direction in z 110; do
  echo "=== moment along $direction ==="; date
  "$PY" -u "$REPO/notes/incompat/magwedge-ver/paw.py" "$direction" 4 4 3
  echo "exit $?"
done
date
