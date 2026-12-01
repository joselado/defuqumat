"""What ``_gap_middle`` returns on stand-in sets that are not an insulator with one level
(the review of the fixes of Stage 5, 2026-11-30). No SCF.

Each case prints the level returned, or the refusal, beside what the run holds.

Run from the worktree root:
    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage5/review_fixes_checks/gap_middle_probe.py
"""

from types import SimpleNamespace

import numpy as np

import defuqumat

print("defuqumat from", defuqumat.__file__)
from defuqumat.scf.occupations import spin_electron_counts  # noqa: E402
from defuqumat.workflows.exchange import _gap_middle  # noqa: E402


def sets(up, down, excluded=(), solved=None):
    def one(e):
        e = np.asarray(e, dtype=float)
        return SimpleNamespace(eigenvalues=e, kpoints=np.zeros((len(e), 3)),
                               excluded_bands=tuple(excluded), num_bands=e.shape[1],
                               solved_bands=solved or e.shape[1] + len(excluded))
    return one(up), one(down)


def show(name, nelec, up, down, said, **kw):
    try:
        level = _gap_middle(SimpleNamespace(nelec=nelec), *sets(up, down, **kw))
        below = [[int(np.sum(np.asarray(c)[k] < level)) for k in range(len(c))] for c in (up, down)]
        print(f"{name}\n    returns {level:.4f}; kept states below it per k: up {below[0]}, "
              f"down {below[1]}\n    {said}")
    except NotImplementedError as error:
        print(f"{name}\n    refused: {str(error)[:90]}...\n    {said}")


# 1. a metal taken as a step (tetrahedra): one band crosses the level, 3 k-points
up = [[0.0, 1.00, 5.0], [0.1, 1.40, 5.1], [0.2, 1.80, 5.2]]
down = [[0.0, 1.20, 5.0], [0.1, 1.60, 5.1], [0.2, 2.00, 5.2]]
show("1. a metal under tetrahedra, 3 electrons (1.5 per channel on average)", 3.0, up, down,
     "the count below the level changes with k, so the state is a metal; no refusal, and the "
     "message 'for a metal, use a smearing' is not reached")

# 2. a count that is not whole
show("2. the same bands, 2.9 electrons (8.7 states on 3 points)", 2.9, up, down,
     "round() takes 9 states; fermi_level_for_count refuses this count, _gap_middle does not")

# 3. fixed occupations with a held moment: tot_magnetization = 2, 8 electrons, so the run
#    fills 5 up and 3 down (spin_electron_counts); the splitting is smaller than the gap
print("   spin_electron_counts(8, 2) =", spin_electron_counts(8.0, 2.0))
up = [[0.0, 1.0, 2.0, 3.0, 10.0, 11.0], [0.1, 1.1, 2.1, 3.1, 10.1, 11.1]]
down = [[0.5, 1.5, 2.5, 3.5, 10.5, 11.5], [0.6, 1.6, 2.6, 3.6, 10.6, 11.6]]
show("3. fixed occupations, 8 electrons held at a moment of 2 (the run fills 5 up, 3 down)",
     8.0, up, down,
     "the pooled level fills 4 and 4: not the run's occupations, and not refused, although "
     "this is the constrained moment the message names")

# 4. an excluded band below the set that is empty in one channel: 8 electrons, moment 4,
#    the run fills 6 up and 2 down; bands 1 to 3 excluded, so band 3 down is empty
up = [[3.0, 4.0, 5.0, 10.0], [3.1, 4.1, 5.1, 10.1]]          # bands 4.. of the up channel
down = [[6.0, 7.0, 8.0, 12.0], [6.1, 7.1, 8.1, 12.1]]        # bands 4.. of the down channel
show("4. bands 1 to 3 excluded, 8 electrons at a moment of 4 (6 up, 2 down: band 3 down is empty)",
     8.0, up, down,
     "the run holds 3 kept up states and no kept down state per k (a level between 5.1 and "
     "6.0); the count takes 2 per channel away for each excluded band and returns another",
     excluded=(1, 2, 3))
