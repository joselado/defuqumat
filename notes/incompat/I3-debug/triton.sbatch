#!/bin/bash
# I3 debug on Triton's CPUs: the on-site force constant of bismuthene, DFPT
# against a central difference of the forces (notes/incompat/I3-debug/harness.py),
# on bismuthene-epsilon-us-soc.in (20/160 Ry, 4x4x1, conv_thr 1e-14).
#
#   task 0  soc     dfpt  tr2 = 1e-16 (the record's comparison point), then 1e-18
#   task 1  soc     dfpt  tr2 = 1e-20
#   task 2  scalar  both  the same cell with the scalar Bi file, nspin = 1 (the
#                         control): fd along z (h = 0.01, then 0.005), then dfpt
#                         at 1e-16, 1e-18, 1e-20; then the z row at h = 0.01 with
#                         nbnd = 22 (random vectors beside the 18 atomic orbitals),
#                         the check that no displaced SCF locked into a wrong
#                         occupied manifold;
#           soc     fd    atom 0 along z, then x; h = 0.01, then 0.005; the raw
#                         forces and the energy curvature; then the z row at
#                         h = 0.01 with nbnd = 40 (36 atomic spinor orbitals)
#   task 3  scalar-lda both  the input_dft = 'PZ' anomaly at the committed 20/160
#                         Ry, with nbnd = 22 (the start that does not lock,
#                         OPEN.md Part XXXIII item 1): fd along z and x at
#                         h = 0.01 with the energy curvature beside it, then
#                         dfpt at tr2 = 1e-14 with S_x and S_z. About 10 min,
#                         below the 15 to 20 min of the rule, asked for as its own
#                         task by the coordinator.
#
# The PZ arm is not a control of the spin-orbit question: its z forces disagree
# with its energy curvature (notes/incompat/I3-debug/smoke/smoke-soclda-12b.log
# and smoke-scalarlda-12-nb22.log). Task 3 asks whether that survives 20/160.
# (Withdrawn 2026-11-27: this comment also said the 12/96 DFPT matrix was not
# translation invariant, S_x = -1.4. Those smoke loops stopped at tr2 = 1e-8;
# a loop stopped there reports converged and returns a matrix off by order one,
# and the same kind of arm at 1e-14 meets its finite difference to 0.1 per cent.)
#
# Not submitted by any tool here (CLAUDE.local.md): by hand, after `sbatch --test-only`.
#
#   sbatch --partition=batch-csl --array=0-3 notes/incompat/I3-debug/triton.sbatch
#
# Sizes, from the smoke runs of 2026-11-26 on the workstation (4 threads, the
# harness itself, the logs in smoke/) and the October D22 timings of the same cell:
# time  soc at 12/96 Ry: SCF 35 s, a DFPT pass 29 s (14 passes to 1e-14), a
#       displaced SCF 18 s; scalar at 20/160: SCF 15 s, a pass 16 s (11 passes to
#       1e-14), a displaced SCF 10 s and its forces 4 s; an x-displaced soc SCF
#       has 10 k-points against 4 and starts without a seed, 60 s at 12/96. The
#       loop gains about one order of |ddv_scf|^2 a pass, and the soc arrays at
#       20/160 are 2.2 to 2.8 times those at 12/96, so a soc pass is 30 to 75 s
#       and task 0 or 1 about 20 to 45 min, task 2 about 30 to 50 min. D22 in
#       October: SCF 37 s, DFPT 354 s at 1e-14 and 695 s at 1e-16, one core.
#       6 h is the margin for an unknown pass count at 1e-20.
# mem   soc at 12/96 peaked at 3.3 GB with the forces, scalar at 20/160 at 2.2 GB,
#       so about 7 to 9 GB for soc at 20/160 before the 40 bands and the x wedge;
#       32G is the margin, since an out-of-memory kill costs a round trip.
#SBATCH --job-name=inc-I3dbg
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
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
run() { echo "=== $* ==="; date; "$PY" -u "$H" "$@"; echo "exit $? ($1 $2)"; date; }
case "$SLURM_ARRAY_TASK_ID" in
  0) run soc dfpt "$J-soc-dfpt-16-18.json" --tr2 1e-16,1e-18 ;;
  1) run soc dfpt "$J-soc-dfpt-20.json" --tr2 1e-20 ;;
  2) run scalar both "$J-scalar.json" --tr2 1e-16,1e-18,1e-20 --h 0.01,0.005
     run scalar fd "$J-scalar-fd-nbnd22.json" --dirs z --h 0.01 --nbnd 22
     run soc fd "$J-soc-fd.json" --dirs z,x --h 0.01,0.005
     run soc fd "$J-soc-fd-nbnd40.json" --dirs z --h 0.01 --nbnd 40 ;;
  3) run scalar-lda both "$J-scalar-lda.json" --tr2 1e-14 --h 0.01 --dirs z,x --nbnd 22 ;;
esac
