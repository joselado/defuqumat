#!/usr/bin/env bash
# Mutations of _spin_orbit_symmetry against the FAST tests only (never -m slow).
# Each mutation is a sed on a line of defuqumat/projwfc/projections.py at 5b5c11e4,
# the file is restored with git checkout after each, and nothing mutated is committed.
# usage: mutate.sh [names...]   (default: all, baseline first)
W=/u/40/ladovj1/data/Documents/programs/claude/defuqumat/.claude/worktrees/agent-a6b784063fa1b10fb
F=$W/defuqumat/projwfc/projections.py
PY1=/tmp/claude-3291340/-u-40-ladovj1-data-Documents-programs-claude-defuqumat/3d37ee5e-fa47-493f-95ac-b3c315b9a589/scratchpad/py1.sh
TESTS="tests/unit/test_projwfc.py tests/unit/test_projection_kramers_p1.py"
export PYTHONPATH=$W
export DEFUQUMAT_QE_ROOT=/u/40/ladovj1/data/Documents/programs/claude/defuqumat/quantum_espresso/qe-7.5-ReleasePack/qe-7.5

mutate() {
  case "$1" in
    baseline) ;;
    row) sed -i '388s/if t_rev\[s\] and time_reversed == "flip":/if False:/' "$F" ;;
    kramers) sed -i '398s/partner=None if domag else jnp.asarray(partner),/partner=jnp.asarray(partner),/' "$F" ;;
    irt) sed -i '384s/int(mapping\[s, channel.atom\])/(channel.atom if t_rev[s] else int(mapping[s, channel.atom]))/' "$F" ;;
    # exp(4 pi i sum f) is 1 on cobalt (sum f = 3/2) and on nickel (f = 0): an identity, not a
    # mutation. exp(2 pi i f_x) is exp(2 pi i/3) on cobalt's 12 operations that swap the atoms.
    phase2) sed -i '392i\    coefficients = coefficients * np.exp(4j * np.pi * np.asarray(symmetries.translation_array()).sum(axis=1))[:, None, None]' "$F" ;;
    phase) sed -i '392i\    coefficients = coefficients * np.exp(2j * np.pi * np.asarray(symmetries.translation_array())[:, 0])[:, None, None]' "$F" ;;
    valueerror) sed -i '338s/if np.any(t_rev) and not domag:/if False:/' "$F" ;;
    naive) sed -i '348s/if np.any(t_rev) and time_reversed != "naive":/if False:/' "$F" ;;
  esac
}

names=${*:-baseline row kramers irt phase2 valueerror naive}
cd "$W" || exit 1
for name in $names; do
  mutate "$name"
  echo "=== $name: $(git -C "$W" diff --stat -- defuqumat/projwfc/projections.py | tail -1)"
  git -C "$W" diff -U0 -- defuqumat/projwfc/projections.py | grep '^[-+] ' | head -4
  PY1_WAIT=3000 "$PY1" -m pytest -m 'not slow' -rfs -q -p no:cacheprovider $TESTS 2>&1 \
    | grep -E "passed|failed|FAILED|SKIPPED|error" | tail -12
  git -C "$W" checkout -- defuqumat/projwfc/projections.py
done
git -C "$W" status --short -- defuqumat/projwfc/projections.py
