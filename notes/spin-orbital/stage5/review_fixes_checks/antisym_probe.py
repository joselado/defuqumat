"""Where the antisymmetric part of the exchange comes from under ``exclude_bands`` (the
review of the fixes of Stage 5, 2026-11-30).

Held silicon of ``tests/unit/test_exchange_workflow.py`` (2x2x2, nosym, tot_magnetization
0.4). On a mesh of 2 every k is its own -k and the home-gauge phases are +-1, so
``Im J(R)`` can only come from a home-gauge ``H_sigma(k)`` that is not real. For each case
the script prints, per channel and per mesh point: ``max |Im H(k)|``, the gap across each
cut of the kept set (from a direct solve of 18 bands), and the smallest singular value of
the projection matrix on the kept bands, the number of its singular values below 1e-6 (the
rank it lacks) and the energies of the bands that carry the left null space. Then
``max |Im J| / max |J|`` of the sum. The arrays go to ``antisym_probe.npz`` for
``antisym_lowdin.py``.

Run from the worktree root:
    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage5/review_fixes_checks/antisym_probe.py
"""

import sys
from pathlib import Path

import numpy as np

import defuqumat

print("defuqumat from", defuqumat.__file__)
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tests" / "unit"))

import defuqumat.workflows.exchange as flow  # noqa: E402
from defuqumat.wannier.exchange import home_gauge  # noqa: E402
from defuqumat.wannier.interpolation import hamiltonian_at  # noqa: E402
from test_exchange_workflow import PROJECTIONS, _OPEN, _silicon  # noqa: E402

flow.MAX_IMAGINARY = np.inf          # measured here, not refused
NB = 18
OUT = {}

calc = _silicon({"starting_magnetization(1)": 0.5, "tot_magnetization": 0.4})
result = calc.get_scf(conv_thr=1e-11)
assert result.converged


def direct(points):
    from defuqumat.system.kpoints import KPoints
    from defuqumat.workflows.nscf import fixed_density_bands

    kpoints = KPoints.from_crystal(points, np.full(len(points), 1.0 / len(points)),
                                   calc.system.cell, precision=calc.system.kpoints.precision)
    _, _, e = fixed_density_bands(calc.system, calc.pseudos, result.density, kpoints=kpoints,
                                  nbnd=NB, conv_thr=1e-10)
    return np.asarray(e, dtype=float)


def raw(w):
    shifted, count = (None, None) if w.ws_shifts is None else w.ws_shifts
    return hamiltonian_at(w.kpoints, w.rvectors, w.degeneracy, w.hoppings, shifted, count)


def case(name, num_wann, projections, energies, sites=(0, 1), mismatch=None, **options):
    options.setdefault("engine_options", dict(num_iter=0))
    sets = [calc.get_wannier(num_wann, projections, spin=s, keep_states=True, **options)
            for s in (0, 1)]
    up, down = sets
    kept = flow._kept_bands(up)
    print(f"\n=== {name}: kept bands {kept[0] + 1} to {kept[-1] + 1} "
          f"(excluded {up.excluded_bands}), {num_wann} functions", flush=True)
    print("  spin k   max|Im H(k)|   gap below   gap above   min sv of A  lacking  "
          "bands of the left null space (eV)   crystal k")
    worst = 0.0
    for s, w in enumerate(sets):
        h = home_gauge(raw(w), w.kpoints, w.function_cells)
        amn = np.asarray(w.amn)                       # (num_bands, num_wann, nk)
        for k in range(len(w.kpoints)):
            e = energies[s, k]
            below = e[kept[0]] - e[kept[0] - 1] if kept[0] > 0 else np.inf
            above = e[kept[-1] + 1] - e[kept[-1]]
            left, sv, _ = np.linalg.svd(amn[:, :, k], full_matrices=False)
            null = sv < 1.0e-6
            weight = (np.abs(left[:, null]) ** 2).sum(axis=1)
            carried = sorted(set(np.round((e[kept][weight > 1e-3] - energies[s].min())
                                          * 13.605693, 2).tolist()))
            im = np.abs(h[k].imag).max()
            worst = max(worst, im)
            print(f"  {s}    {k}   {im:10.2e}   {below:10.2e}  {above:10.2e}  {sv.min():10.2e}  "
                  f"{int(null.sum())}   {carried}   {np.round(w.kpoints[k], 3).tolist()}")
            OUT[f"{name}/imh/{s}/{k}"] = im
        tag = name.split()[0]
        OUT[f"{tag}/amn/{s}"] = amn
        OUT[f"{tag}/u/{s}"] = np.asarray(w.u_matrix)
        OUT[f"{tag}/eig/{s}"] = np.asarray(w.eigenvalues)
        OUT[f"{tag}/h/{s}"] = h
        OUT[f"{tag}/cells/{s}"] = np.asarray(w.function_cells)
        OUT[f"{tag}/kpoints"] = np.asarray(w.kpoints)
        # the mesh energies of the set against the direct solve, as a check of the columns
        print(f"  spin {s}: |eigenvalues - direct[kept]| max "
              f"{np.abs(np.asarray(w.eigenvalues) - energies[s][:, kept]).max():.1e} Ry")
    r = flow.exchange_from_wannier(up, down, fermi_energy=float(result.fermi_energy_up),
                                   degauss=calc.system.degauss, smearing=calc.system.smearing,
                                   max_band_distance=None, sites=list(sites),
                                   **(dict(max_occupied_mismatch=np.inf) if mismatch else {}),
                                   **_OPEN)
    print(f"  occupied mismatch {r.occupied_mismatch:.2e} Ry")
    scale = np.abs(r.couplings).max()
    xq = r.model.x
    print(f"  max |Im J(R)| / max |J| = {r.imaginary / scale:.3e}   (max |J| = {scale:.3e} Ry, "
          f"moments {np.round(r.moments, 4).tolist()})")
    print(f"  max |Im X_ab(q)| per q: {np.abs(xq.imag).max(axis=(1, 2)).round(9).tolist()}")
    print(f"  worst max|Im H(k)| = {worst:.2e}", flush=True)
    OUT[f"{name}/imj"] = r.imaginary / scale
    OUT[f"{name}/scale"] = scale
    return r


probe = calc.get_wannier(8, PROJECTIONS, spin=0, num_bands=8, engine_options=dict(num_iter=0))
energies = direct(np.asarray(probe.kpoints, dtype=float))
OUT["energies"] = energies
print("\nthe bands on the mesh, up channel, eV from the lowest (18 bands):")
for k in range(energies.shape[1]):
    print("  k", k, np.round((energies[0, k] - energies[0].min()) * 13.605693, 3).tolist())
gaps = (energies[:, :, 1:] - energies[:, :, :-1]).min(axis=(0, 1))
open_cuts = [n + 1 for n in range(NB - 1) if gaps[n] > 1e-4]
print("\ncuts n|n+1 open at every point of both channels (gap > 1e-4 Ry):", open_cuts)
print("smallest gap of each cut over the mesh, Ry:", np.array2string(gaps, precision=1))

case("A control: bands 1-8", 8, PROJECTIONS, energies, num_bands=8)
case("B exclude (1,2)", 8, PROJECTIONS, energies, num_bands=8, exclude_bands=(1, 2))
case("C exclude (1,2,3,4)", 8, PROJECTIONS, energies, num_bands=8, exclude_bands=(1, 2, 3, 4))
# the solver's rotation inside a multiplet moves with the threshold: does Im J move with it
case("C' as C at conv_thr 1e-7", 8, PROJECTIONS, energies, num_bands=8,
     exclude_bands=(1, 2, 3, 4), conv_thr=1e-7)
# the same upper cut 12|13 without exclude_bands: 12 bands, 8 functions, projection only
case("D bands 1-12, no exclusion", 8, PROJECTIONS, energies, mismatch=True, num_bands=12,
     engine_options=dict(num_iter=0, dis_num_iter=0))
# an exclusion whose two cuts are open: bands 5 to 8, four functions
four = ["f=0,0,0:s", "f=0,0,0:px", "f=-0.75,0.25,0.25:py", "f=-0.75,0.25,0.25:pz"]
case("E exclude (1,2,3,4), bands 5-8", 4, four, energies, num_bands=4,
     exclude_bands=(1, 2, 3, 4))
# an exclusion with an upper cut that is open, if there is one above 12
for top in [n for n in open_cuts if 12 < n <= NB - 2][:1]:
    case(f"F exclude (1,2,3,4), bands 5-{top}", 8, PROJECTIONS, energies, mismatch=True,
         num_bands=top - 4,
         exclude_bands=(1, 2, 3, 4), engine_options=dict(num_iter=0, dis_num_iter=0))
for bottom in [n for n in open_cuts if n in (1, 2, 3)][:1]:
    tops = [n for n in open_cuts if n >= bottom + 8][:1]
    for top in tops:
        case(f"G exclude 1..{bottom}, bands {bottom + 1}-{top}", 8, PROJECTIONS, energies,
             mismatch=True,
             num_bands=top - bottom, exclude_bands=tuple(range(1, bottom + 1)),
             engine_options=dict(num_iter=0, dis_num_iter=0))

np.savez(Path(__file__).with_suffix(".npz"), **{k.replace("/", "__"): v for k, v in OUT.items()})
