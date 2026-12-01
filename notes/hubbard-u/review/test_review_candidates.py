"""Candidate fast tests from the second read of P219 (not in the gate; run by mutate.sh).

1. ``hubbard_u_response`` end to end on AlAs 1x1x1 (nspin = 1, fixed occupations, the
   As 4p shell), against the author's numbers and pw.x's in the record: -0.10020 and
   -0.07346 per eV here, -0.10012 and -0.07344 in pw.x, U = 3.6335 eV without the
   background (pw.x 3.6285). About 4 s of SCF. It is the only fast test that runs the
   workflow itself, so it is what kills the mutations of the SCF chain (history[0], the
   factor 2 of nspin = 1, bare and screened swapped, the default background).
2. The translation fill on a 3x1x1 chain with two sublattices, whose response from
   sublattice 0 to sublattice 1 is not even in R: with one site and n = 2 (the gate's
   chain) R and -R are the same cell, so a fill with R'-R written R-R' passes there.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from defuqumat.workflows.hubbard_u import HubbardResponse, ResponsePlan

ROOT = Path(__file__).resolve().parents[3]


def test_alas_end_to_end():
    from defuqumat import Calculator
    from defuqumat.io.pwin import format_pw_input, read_pw_input

    text = format_pw_input(read_pw_input(ROOT / "tests" / "data" / "qe" / "alas-ldau.in"))
    text = text.replace("4 4 4 0 0 0", "2 2 2 0 0 0")
    calc = Calculator.from_text(text, pseudo_dir=ROOT / "tests" / "data" / "pseudo")
    r = calc.get_hubbard_u(supercell=(1, 1, 1), conv_thr=1e-12)
    print(r.summary())
    assert r.bare_slopes[0, 0] == pytest.approx(-0.10016, abs=2e-4)
    assert r.screened_slopes[0, 0] == pytest.approx(-0.07345, abs=1e-4)
    assert r.u("no")[1] == pytest.approx(3.631, abs=2e-2)
    # the default background is the neutral one (with one site it gives a quarter of
    # u('no'), which finding 5 of REVIEW.md proposes to refuse, so it is not asserted)
    assert r.background == "neutral"
    # the bare line is the first iteration: far from the screened one
    assert r.bare_slopes[0, 0] < 1.2 * r.screened_slopes[0, 0]


def _chain_plan():
    n = 3
    cells = [(c, 0, 0) for c in range(n)]
    sites, site_atom, site_cell = [], [], []
    for ci, c in enumerate(cells):
        for a in (0, 1):
            sites.append(ci * 2 + a)
            site_atom.append(a)
            site_cell.append(c)
    return ResponsePlan(supercell=(n, 1, 1), ground="", species_parent=(0, 1),
                        sites=tuple(sites), site_atom=tuple(site_atom),
                        site_cell=tuple(site_cell),
                        perturbed_atoms={0: (0, "X1", "3d"), 1: (1, "X2", "3d")}, nspin=2)


def test_translation_fill_with_two_sublattices_and_three_cells():
    plan = _chain_plan()
    n = 3
    f00 = {0: -1.0, 1: 0.2, 2: 0.2}         # even in R, as chi_{(0,0),(0,R)} must be
    f11 = {0: -0.9, 1: 0.15, 2: 0.15}
    f01 = {0: 0.5, 1: 0.3, 2: 0.07}          # not even in R
    f10 = {r: f01[(-r) % n] for r in range(n)}
    f = {(0, 0): f00, (1, 1): f11, (0, 1): f01, (1, 0): f10}
    size = len(plan.sites)
    full = np.zeros((size, size))
    for i, (a, c) in enumerate(zip(plan.site_atom, plan.site_cell)):
        for j, (b, d) in enumerate(zip(plan.site_atom, plan.site_cell)):
            full[i, j] = f[(a, b)][(d[0] - c[0]) % n]
    assert np.allclose(full, full.T)
    rows = np.array([full[plan.sites.index(0)], full[plan.sites.index(1)]])
    alphas = np.array([-0.1, 0.1])
    ground = np.full(size, 7.0)
    bare = ground[None, None, :] + alphas[None, :, None] * rows[:, None, :]
    response = HubbardResponse(plan=plan, alphas=alphas, perturbed=(0, 1), ground=ground,
                               bare=bare, screened=0.2 * bare + 0.8 * ground, background="no")
    assert response.asymmetry["bare"] < 1e-12
    assert np.allclose(response.chi0, full)
