#!/usr/bin/env bash
# Build one patch per mutation against the branch head b04c3ba3 (run from the worktree root).
# Each patch is a sed on a scratch copy, diffed back, so the tree is never edited here.
set -euo pipefail
ROOT=$(pwd)
OUT=$ROOT/notes/incompat/spiral-forces-verify/mutations
SCRATCH=${SCRATCH:?set SCRATCH to a scratch directory}
mkdir -p "$OUT" "$SCRATCH"

mk() {
  local name=$1 file=$2
  shift 2
  rm -rf "$SCRATCH/a" "$SCRATCH/b"
  mkdir -p "$SCRATCH/a/$(dirname "$file")" "$SCRATCH/b/$(dirname "$file")"
  git show "b04c3ba3:$file" > "$SCRATCH/a/$file"
  cp "$SCRATCH/a/$file" "$SCRATCH/b/$file"
  sed -i "$@" "$SCRATCH/b/$file"
  (cd "$SCRATCH" && diff -u "a/$file" "b/$file" || true) > "$OUT/$name.patch"
  echo "$name: $(grep -c '^[-+][^-+]' "$OUT/$name.patch") changed lines"
}

mk M1-no-strained-table defuqumat/scf/driver.py \
  '4361s/        if self.cross_augmentation is not None:/        if False and self.cross_augmentation is not None:/'
mk M2-unstrained-q-shift defuqumat/scf/driver.py \
  '/dtype=cell.bg.dtype) @ cell.bg)/s/@ cell.bg)/@ self.system.cell.bg)/'
mk M3-no-shift-extent defuqumat/pseudo/augmentation.py \
  's/shift=shift, exact=True, shift_extent=shift_extent,/shift=shift, exact=True,/'
mk M4-atcell-unshifted-list defuqumat/scf/driver.py '4173,4174d'
mk M5-atcell-stale-qcart defuqumat/scf/driver.py '4175,4176d'
mk M6-no-fr-paw-guard defuqumat/forces/energy.py \
  's/    if getattr(calculation, "is_paw", False) and getattr(calculation, "lspinorb", False):/    if False:/'
mk M7-no-norm-atomic-guard defuqumat/forces/energy.py \
  's/    if (hubbard is not None and hubbard.projectors not in SPIRAL_FORCE_HUBBARD_PROJECTORS/    if (False and hubbard is not None and hubbard.projectors not in SPIRAL_FORCE_HUBBARD_PROJECTORS/'
mk M8-transposed-bg-shift defuqumat/scf/driver.py \
  '/dtype=cell.bg.dtype) @ cell.bg)/s/@ cell.bg)/@ cell.bg.T)/'
