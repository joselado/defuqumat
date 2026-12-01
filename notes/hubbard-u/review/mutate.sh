#!/usr/bin/env bash
# Mutation check of P219's fast tests (second read).
# Usage: PY1=... DEFUQUMAT_QE_ROOT=... [ONLY=<regex>] mutate.sh <throwaway worktree of hubbard-u-lr>
# Each mutation is applied to a clean checkout of defuqumat/ in that worktree, then the gate's
# tests/unit/test_hubbard_u.py (the AlAs SCF test only where the mutation can reach it) and the
# review's candidate tests (test_review_candidates.py) are run, one Python at a time (py1.sh).
set -u
MUT=$1
HERE=$(cd "$(dirname "$0")" && pwd)
PY1=${PY1:?set PY1 to the one-Python wrapper tools/local/py1.sh of the main checkout}
QE=${DEFUQUMAT_QE_ROOT:?set DEFUQUMAT_QE_ROOT to quantum_espresso/qe-7.5-ReleasePack/qe-7.5 of the main checkout}
mkdir -p "$MUT/notes/hubbard-u/review"
cp "$HERE/test_review_candidates.py" "$MUT/notes/hubbard-u/review/"
W=defuqumat/workflows/hubbard_u.py

apply() {  # file, old, new: exact replacement, which must occur once
  python3 - "$MUT/$1" "$2" "$3" <<'EOF'
import sys
path, old, new = sys.argv[1:4]
text = open(path).read()
assert text.count(old) == 1, (path, old, text.count(old))
open(path, "w").write(text.replace(old, new))
EOF
}

run() {  # name, whether the AlAs SCF test of the gate is included
  local name=$1 alas=$2 sel
  sel=(-k "not alas")
  [ "$alas" = yes ] && sel=()
  local gate cand
  gate=$(cd "$MUT" && PYTHONPATH="$MUT" DEFUQUMAT_QE_ROOT="$QE" PY1_WAIT=1800 "$PY1" -m pytest -q -p no:cacheprovider \
         tests/unit/test_hubbard_u.py "${sel[@]}" 2>&1 | tail -1)
  cand=$(cd "$MUT" && PYTHONPATH="$MUT" PY1_WAIT=1800 "$PY1" -m pytest -q -p no:cacheprovider \
         notes/hubbard-u/review/test_review_candidates.py 2>&1 | tail -1)
  printf '%-28s gate: %-40s candidates: %s\n' "$name" "$gate" "$cand"
}

mutant() {  # name, alas, file, old, new
  [ -n "${ONLY:-}" ] && ! [[ $1 =~ $ONLY ]] && return 0
  git -C "$MUT" checkout -q -- defuqumat
  apply "$3" "$4" "$5" && run "$1" "$2"
}

git -C "$MUT" checkout -q -- defuqumat
(cd "$MUT" && PYTHONPATH="$MUT" "$PY1" -c "import defuqumat; print('defuqumat from', defuqumat.__file__)")
[ -z "${ONLY:-}" ] && run baseline yes

mutant M1a-alpha-sign-energy yes defuqumat/hubbard/energy.py \
  'np.where(first, alpha + 0.5 * effective, 0.0)' 'np.where(first, -alpha + 0.5 * effective, 0.0)'
mutant M1b-alpha-sign-card no $W \
  'f"ALPHA {label}-{shell} {float(alpha)!r}"' 'f"ALPHA {label}-{shell} {-float(alpha)!r}"'
mutant M2a-inverse-swapped no $W \
  'return np.linalg.inv(extended(chi0)) - np.linalg.inv(extended(chi))' \
  'return np.linalg.inv(extended(chi)) - np.linalg.inv(extended(chi0))'
mutant M2b-chi0-chi-properties no $W \
  'symmetrised, 1/eV."""
        return self._matrix(self.bare_slopes)[0]' \
  'symmetrised, 1/eV."""
        return self._matrix(self.screened_slopes)[0]'
mutant M2c-bare-screened-runs no $W \
  'iterations[p, k] = result.iterations' \
  'iterations[p, k] = result.iterations; bare[p, k], screened[p, k] = screened[p, k].copy(), bare[p, k].copy()'
mutant M3a-corner-dropped no $W \
  'out[size, size] = -out[:size, size].sum()' 'out[size, size] = 0.0'
mutant M3b-column-dropped no $W \
  'out[:size, size] = -m.sum(axis=1)' 'out[:size, size] = 0.0'
mutant M3c-neutral-is-no no $W \
  'if background == "no":
            return m' 'if background in ("no", "neutral"):
            return m'
mutant M3d-default-background no $W \
  '    background: str = "neutral"
    #: Iterations' '    background: str = "no"
    #: Iterations'
mutant M3e-default-background-facade no defuqumat/calculator.py \
  'background: str = "neutral", **options):' 'background: str = "no", **options):'
mutant M4a-fill-R-to-minusR no $W \
  'relative = tuple((dj - ci) % nk' 'relative = tuple((ci - dj) % nk'
mutant M4b-fill-index-transposed no $W \
  'chi[i, j] = slopes[row_of[a], index[(b, relative)]]' 'chi[j, i] = slopes[row_of[a], index[(b, relative)]]'
mutant M5-nspin1-factor no $W \
  '* (2.0 if nspin == 1 else 1.0)' '* 1.0'
mutant M6-history-last no $W \
  'result.history[0]["hubbard_traces"]' 'result.history[-1]["hubbard_traces"]'
mutant M7-orbit-guard-dropped no $W \
  '    require_alone_in_its_orbit(gs_calc, [plan.perturbed_atoms[a][0] for a in perturbed])' '    pass'
mutant M8-bare-through-ground no $W \
  'return self._fit(self.bare, with_ground=False)[0]' 'return self._fit(self.bare, with_ground=True)[0]'
mutant M9-alpha-refusal-dropped no defuqumat/system/builder.py \
  '        _refuse_alpha_with_a_u(entries)' '        pass'
mutant M10-no-species-split no $W \
  'if counts[label] > 1:' 'if False:'
mutant M11-mesh-not-divided no $W \
  '(" ".join(str(m // k) for m, k in zip(mesh, n))' '(" ".join(str(m) for m, k in zip(mesh, n))'
git -C "$MUT" checkout -q -- defuqumat
