"""The warning of ``fermi_level_for_count`` for Methfessel-Paxton and cold occupations: what
it says on an insulator, on a dense metal, at a small width, and what it costs (the review
of the fixes of Stage 5, 2026-11-30). No SCF.

Run from the worktree root:
    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage5/review_fixes_checks/warning_probe.py
"""

import time
import warnings

import numpy as np

import defuqumat

print("defuqumat from", defuqumat.__file__)
import defuqumat.wannier.exchange as xc  # noqa: E402
from defuqumat.wannier.exchange import fermi_level_for_count, occupations  # noqa: E402


def call(name, energies, nelec, degauss, ngauss, repeat=1):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        for _ in range(repeat):
            level = fermi_level_for_count(energies, nelec, degauss, ngauss)
        wall = (time.perf_counter() - t0) / repeat
    said = [str(w.message)[:75] for w in caught[:1]]
    f = occupations(np.asarray(energies), level, degauss, ngauss)
    print(f"{name}\n    level {level:.6f}, f in [{f.min():.4f}, {f.max():.4f}], "
          f"count {f.sum() / np.asarray(energies).shape[1]:.9f}, {wall:.3f} s per call"
          f"\n    warning: {said or 'none'}")
    return level, wall


rng = np.random.default_rng(3)
# 1. an insulator: 4 bands in [0, 0.4], 4 in [0.9, 1.3] Ry per channel, 64 points
valence = rng.uniform(0.0, 0.4, size=(2, 64, 4))
conduction = rng.uniform(0.9, 1.3, size=(2, 64, 4))
insulator = np.sort(np.concatenate([valence, conduction], axis=2), axis=2)
for ngauss, label in ((1, "Methfessel-Paxton"), (-1, "cold"), (0, "Gaussian")):
    level, _ = call(f"1. an insulator with a gap of 0.5 Ry (edges {valence.max():.4f} and "
                    f"{conduction.min():.4f}), 8 electrons, width 0.02, {label}",
                    insulator, 8.0, 0.02, ngauss)

# 2. a dense metal: 18 bands in [0, 1.5] Ry, 512 points (the size of an 8x8x8 model of 18
#    functions), with the level inside the bands
metal = rng.uniform(0.0, 1.5, size=(2, 512, 18))
for ngauss, label in ((1, "Methfessel-Paxton"), (-1, "cold")):
    call(f"2. a dense metal, 18 functions on 512 points, 14.3 electrons, width 0.01, {label}",
         metal, 14.3, 0.01, ngauss)

# 3. the resolution: the scan has at most 4001 points over the span plus 80 widths
for degauss in (0.01, 0.002, 0.0005):
    flat = np.sort(metal.ravel())
    span = (flat[-1] - flat[0]) + 80.0 * degauss
    npts = int(min(4001, max(201, np.ceil(4.0 * span / degauss))))
    print(f"3. width {degauss}: {npts} points, a step of {span / (npts - 1) / degauss:.2f} widths")

# 4. the two levels of the unit test, 0.3 Ry apart, at smaller widths with the cap in force
two = np.array([[[0.0, 0.3]], [[0.0, 0.3]]])
for degauss in (0.1, 0.01):
    call(f"4. the two levels of the unit test, 2 electrons, width {degauss}, Methfessel-Paxton",
         two, 2.0, degauss, 1)

# 5. the cost against the bisection: the same call with the scan switched off
big = rng.uniform(0.0, 1.5, size=(2, 1728, 18))          # 12x12x12, 18 functions
_, with_scan = call("5. 18 functions on 1728 points, Methfessel-Paxton, width 0.01, with the scan",
                    big, 14.3, 0.01, 1, repeat=2)
keep = xc._warn_several_levels
xc._warn_several_levels = lambda *a, **k: None
_, without = call("   the same without the scan (the 200 bisection steps)", big, 14.3, 0.01, 1,
                  repeat=2)
xc._warn_several_levels = keep
print(f"   the scan costs {with_scan - without:.2f} s of {with_scan:.2f} s")

# 6. the level search of the SCF (scf/occupations.py, efermig's: a Gaussian bisection, then
#    Newton on the true count) on the insulator of 1 and on the two levels of 4
import jax.numpy as jnp  # noqa: E402

from defuqumat.scf.occupations import _bisect_fermi  # noqa: E402


def scf_level(name, energies, nelec, degauss, ngauss):
    e = np.asarray(energies)
    nk = e.shape[1]
    level = float(_bisect_fermi(jnp.asarray(e.reshape(2 * nk, -1)), jnp.full(2 * nk, 1.0 / nk),
                                nelec, degauss, ngauss))
    f = occupations(e, level, degauss, ngauss)
    print(f"6. {name}: the SCF's search gives {level:.6f}, f in [{f.min():.2e}, {f.max():.6f}], "
          f"count {f.sum() / nk:.9f}")


scf_level("the insulator of 1, Methfessel-Paxton", insulator, 8.0, 0.02, 1)
scf_level("the insulator of 1, cold", insulator, 8.0, 0.02, -1)
scf_level("the two levels of 4, width 0.1, Methfessel-Paxton", two, 2.0, 0.1, 1)
scf_level("the two levels of 4, width 0.01, Methfessel-Paxton", two, 2.0, 0.01, 1)
scf_level("the dense metal of 2, Methfessel-Paxton", metal, 14.3, 0.01, 1)
