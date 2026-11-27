#!/bin/bash
# I3 debug, second job: where the converged on-site gap of bismuthene comes from.
# Job 21893026 (triton-21893026/) ruled out the loop's stop: the spin-orbit
# D(0z,0z) is 0.039731 at tr2 = 1e-20 against 0.04454 from the energy
# curvature, and the scalar control's z block is off by a few per cent too.
# The gap is on-site only and equal in the acoustic and the optical channel,
# which is the shape of an atom-against-grid (egg-box) term. This job asks
# three questions with notes/incompat/I3-debug/harness.py:
#
#   task 0  soc, the sheet at crystal z = 1/2: with 81 dense planes along c it
#           sits halfway between two planes instead of on one, so the egg-box
#           phase flips and the physics does not. fd along z (h = 0.01, 0.005),
#           then dfpt at 1e-16 and 1e-18. If the DFPT minus FD gap moves, the gap
#           is in the grid term.
#   task 1  scalar, the same flip; scalar at ecutrho = 320 (the dense grid 2.8
#           times finer, where an egg-box term shrinks and a physical one does
#           not); then the spinor identity on this cell: the scalar file run as
#           a spinor without spin-orbit (spinor-scalar), whose loop must
#           reproduce the scalar arm's 1e-18 matrix (0.09859164, -0.08327922).
#   task 2  soc at ecutrho = 320: fd along z (h = 0.01, 0.005), dfpt at 1e-18.
#   task 3  THE CONTROL FOR THE LIFT, the only task that bears on it: soc dfpt at
#           1e-16 and 1e-18 with --mutate overlap-qq, which replaces qq_so in
#           phonon.overlap_derivatives (the term I3 added) by the collinear
#           1 x qq. The unmutated E_2g is 118.2141 (1e-16) and 118.1789 (1e-18),
#           job 21893026; the spin-orbit shift of E_2g agrees with ph.x to 0.08
#           cm^-1, so the control counts if the mutated E_2g moves by clearly more.
#           The log must show "MUTATION overlap-qq fired".
#
# Tasks 0 to 2 probe the out-of-plane gap of OPEN.md Part XXXIII item 2, which
# the scalar route shares; they do not decide the lift.
#
# Reading checks: the spinor-scalar centre must be -296.177402160556 Ry (the
# scalar arm's), or it locked and its identity row is void; the z = 1/2 rows must
# print a grid of 81 along z, or the egg-box phase did not flip.
#
# Not submitted by any tool here (CLAUDE.local.md): by hand, after `sbatch --test-only`.
#
#   sbatch --partition=batch-csl --array=0-3 notes/incompat/I3-debug/triton2.sbatch
#
# Sizes, from job 21893026 on csl25 (8 CPUs): soc SCF 22 s, its finite
# difference along z at both steps 83 s, its loop 507 s to 1e-16 and 572 s to
# 1e-18 (13 and 15 passes, 38 s a pass), peak 3.6 GB (DFPT) and 6.0 GB (the
# finite differences with the x row); scalar SCF 8 s, loop 107 to 121 s, peak
# 2.1 GB. At ecutrho 320 the dense grid holds 2.8 times the points. So task 0
# about 20 min, task 1 about 20 min, task 2 about 30 min, task 3 about 20 min
# (it is job 21893026's task 0 with the mutation); 4 h is the margin, and
# 32G covers about 15 GB for soc at 320.
#SBATCH --job-name=inc-I3dbg2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/work/ladovj1/calculations/incompat/I3-debug/out/%A_%a.out
#SBATCH --error=/scratch/work/ladovj1/calculations/incompat/I3-debug/out/%A_%a.err

WORK=/scratch/work/ladovj1/calculations/incompat/I3-debug
REPO=${DEFUQUMAT_REPO:-/scratch/work/ladovj1/apps/defuqumat-I3}
PY=/scratch/work/ladovj1/calculations/pypresso-gpu/venv/bin/python3
H=$REPO/notes/incompat/I3-debug/harness.py
# One compilation cache per task: the four tasks of 21893026 shared one and
# printed truncated-entry warnings (harmless, but noise in the .err).
mkdir -p "$WORK/out" "$WORK/cache-cpu-$SLURM_ARRAY_TASK_ID"
unset XLA_PYTHON_CLIENT_PREALLOCATE XLA_PYTHON_CLIENT_MEM_FRACTION \
      DEFUQUMAT_K_BATCH DEFUQUMAT_BAND_BATCH DEFUQUMAT_POOLS
export JAX_PLATFORMS=cpu PYTHONPATH="$REPO" DEFUQUMAT_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DEFUQUMAT_CACHE_DIR="$WORK/cache-cpu-$SLURM_ARRAY_TASK_ID"

echo "=== node ==="; hostname; date; lscpu | grep "Model name"
git -C "$REPO" rev-parse HEAD
cd "$REPO" || exit 1
J="$WORK/out/${SLURM_ARRAY_JOB_ID}"
run() { echo "=== $* ==="; date; "$PY" -u "$H" "$@"; echo "exit $? ($1 $2)"; date; }
case "$SLURM_ARRAY_TASK_ID" in
  0) run soc both "$J-soc-z05.json" --zcrystal 0.5 --tr2 1e-16,1e-18 --h 0.01,0.005 ;;
  1) run scalar both "$J-scalar-z05.json" --zcrystal 0.5 --tr2 1e-18 --h 0.01,0.005
     run scalar both "$J-scalar-320.json" --ecut 20,320 --tr2 1e-18 --h 0.01,0.005
     run spinor-scalar both "$J-spinor-scalar.json" --tr2 1e-18 --h 0.01 ;;
  2) run soc both "$J-soc-320.json" --ecut 20,320 --tr2 1e-18 --h 0.01,0.005 ;;
  3) run soc dfpt "$J-soc-mutated.json" --mutate overlap-qq --tr2 1e-16,1e-18 ;;
esac
