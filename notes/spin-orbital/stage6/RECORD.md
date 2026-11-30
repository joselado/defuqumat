# Stage 6a and 6b: the walking scan and the frozen landscape, the record

This file is the record of the code of Stage 6 (the transport, 6a, 6b) of
`plans/spin-orbital-model.md`. The convention it implements is
`notes/spin-orbital/stage6/TRANSPORT.md`.

## The acceptance of 6b, fixed before the first curvature run (2026-11-30, 23:00)

The check is the ratio

    R = [E_frozen(q + dq) + E_frozen(q - dq) - 2 E(q)] / [E(q + dq) + E(q - dq) - 2 E(q)]

of the frozen curvature to the converged one, the symmetric form of the plan's
`[E_frozen(q') - E(q) - grad E.(q' - q)] / |q' - q|^2` (the linear term cancels, so no
`dE/dq` is needed, which `compute_spiral_gradient` does not give with a U or an
augmentation). It is taken on a cell with one magnetic atom per cell, so that the free
reference has no relative angle to relax, at two values of `dq`.

**6b counts as working if 0.5 <= R <= 2 at both `dq`, and if the copy arm (no transport)
gives an R outside that range or at least twice as far from 1.** Otherwise 6b is recorded
as measured not to work and `J(q)` of Stage 5 is the route.

The ratio on a two-atom cell is recorded too, labelled as contaminated by the relaxed angle
between the atoms (11.4 degrees for dq = 0.06 on the oxygen chain, TRANSPORT.md).
