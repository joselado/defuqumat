"""Stage 5, the chi0 check: J_ab(q) from the static transverse response with site weights,
against the Wannier force theorem on the same SCF, FeO a1g state under nosym and noinv.

    run_chi0.py [--kmesh N] [--nbnd B] [--ecut E] [--radius S] [--q all|i,j,...] [--nowannier]
                [--centre gamma|q]

--radius scales r_m of every species (1.0 is the default sphere). --q picks mesh points by
index (default: all for N = 2, four points for N = 4). --centre q takes the response sphere
|q+G|^2 <= E instead of |G|^2 <= E (tag suffix _cq). Writes chi0_<tag>.json beside itself.
"""
import resource
import sys
import time

import numpy as np

from feo5 import FE, HERE, RECIPE_OPTIONS, dump, projections, seeded
import jax.numpy as jnp
from defuqumat.scf.locals import build_local_regions, default_radii
from defuqumat.tddft.siteexchange import exchange_from_response, site_energies, site_vectors
from defuqumat.tddft.spinchi0 import commensurate_shift, transverse_response
from defuqumat.tddft.spinkernel import exchange_field, goldstone_residual, hubbard_field
from defuqumat.units import RY_TO_EV
from defuqumat.workflows.nscf import fixed_density_states
from defuqumat.workflows.wannier import uniform_mesh

args = sys.argv[1:]


def opt(name, default, kind):
    return kind(args[args.index(name) + 1]) if name in args else default


k = opt("--kmesh", 2, int)
nbnd = opt("--nbnd", 40, int)
ecut = opt("--ecut", 60.0, float)
scale = opt("--radius", 1.0, float)
qsel = opt("--q", "all" if k == 2 else "0,1,27,42", str)
centre = opt("--centre", "gamma", str)
tag = f"k{k}_n{nbnd}_e{ecut:g}_r{scale:g}" + ("_cq" if centre == "q" else "")
mev = RY_TO_EV * 1e3
out = {"kmesh": k, "nbnd": nbnd, "ecut_response": ecut, "radius_scale": scale,
       "sphere_centre": centre}


def save():
    out["maxrss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    dump(f"{HERE}/chi0_{tag}.json", out)


calc, seed = seeded((k,) * 3, state="b", nosym=True, noinv=True)
t0 = time.time()
scf = calc.get_scf(starting_ns=seed, max_iterations=300)
out["scf"] = {"energy": float(scf.total_energy), "iterations": int(scf.iterations),
              "fermi": float(scf.fermi_energy), "wall": time.time() - t0}
print(out["scf"], flush=True)
calculation, _, eig, wfc = fixed_density_states(calc.system, calc.pseudos, scf.density,
                                                nbnd=nbnd, ns=scf.ns, conv_thr=1e-10)
density = jnp.asarray(scf.density)
ns = np.asarray(scf.ns)
volume = float(calculation.system.cell.volume)
regions = None
if scale != 1.0:
    system = calculation.system
    radii = default_radii(system.cell, system.structure) * scale
    regions = build_local_regions(system.cell, system.structure,
                                  tuple(np.asarray(calculation.basis.dense.grid)), radii=radii)
sites = list(FE)
mesh = uniform_mesh((k,) * 3)
picks = range(len(mesh)) if qsel == "all" else [int(x) for x in qsel.split(",")]
out["q"] = []
for iq in picks:
    q = mesh[iq]
    t0 = time.time()
    chi = transverse_response(calculation, wfc, eig, q, np.array([0.0]), ecut_response=ecut,
                              broadening=0.0, sphere_centre=centre)
    beta = site_vectors(calculation, density, chi, q, sites, ns=ns, regions=regions)
    x = exchange_from_response(chi, beta, volume)
    x_plain = exchange_from_response(chi, beta, volume, conjugate=False)
    # Does the gather index miller + umklapp leave half the smooth box (a wrap)?
    _, umklapp = commensurate_shift(calculation, q)
    reach = np.abs(np.asarray(chi.sphere.miller)[None] + np.asarray(umklapp)[:, None]).max(axis=(0, 1))
    half = (np.asarray(calculation.basis.smooth.grid) - 1) // 2
    row = {"index": iq, "q": q, "nm": int(chi.sphere.nm), "x_meV": x * mev,
           "gather_reach": reach, "box_half": half,
           "x_unconjugated_meV": x_plain * mev,
           "wall": time.time() - t0}
    if not np.any(q):
        row["goldstone"] = goldstone_residual(chi, calculation, density, ns=ns)
        grid = np.asarray(calculation.basis.dense.grid)
        miller = np.asarray(chi.sphere.miller) % grid
        coefficients = np.conj(np.fft.fftn(np.asarray(exchange_field(calculation, density)))
                               / float(np.prod(grid)))[miller[:, 0], miller[:, 1], miller[:, 2]]
        full = np.concatenate([coefficients, np.asarray(hubbard_field(calculation, ns, chi))])
        row_sum = -volume * np.conj(np.conj(beta) @ np.asarray(chi.x[0]) @ full)
        energies = site_energies(calculation, density, sites, ns=ns, chi0=chi, regions=regions)
        out["site_energy_mRy"] = energies * 1e3
        out["row_sum_mRy"] = row_sum * 1e3
        out["goldstone"] = row["goldstone"]
        print("goldstone", row["goldstone"], "M_a", energies, "row sums", row_sum, flush=True)
    out["q"].append(row)
    print(iq, q, (x * mev).round(4).tolist(), "wall", round(row["wall"]), flush=True)
    save()

if "--nowannier" not in args:
    ef = float(scf.fermi_energy) * RY_TO_EV
    t0 = time.time()
    r = calc.get_exchange(18, projections(True), num_bands=24, dis_win=(ef - 15.0, None),
                          dis_froz=(ef - 15.0, ef + 2.0), engine_options=dict(RECIPE_OPTIONS),
                          band_check_points=12, max_band_distance=np.inf,
                          max_overlap_distance=np.inf, max_offsite_splitting=np.inf)
    mesh_keys = [tuple(np.round(p, 6)) for p in r.qpoints]
    x_w = {}
    for row in out["q"]:
        iq = mesh_keys.index(tuple(np.round(row["q"], 6)))
        x_w[row["index"]] = (np.einsum("a,b,ab->ab", r.signs, r.signs, r.jq_mesh[iq])
                             + np.diag(r.self_term)) * mev
    out["wannier"] = {"signs": r.signs, "moments": r.moments, "site_energy_mRy": r.site_energy * 1e3,
                      "self_term_meV": r.self_term * mev, "x_meV": x_w,
                      "band_distance_eV": r.band_distance, "overlap_distance": r.overlap_distance,
                      "closure": r.closure, "wall": time.time() - t0,
                      "shells": [(length * 0.529177210903, mean * mev, spread * mev)
                                 for length, mean, spread, _ in r.shells()[:4]]}
    print("wannier", out["wannier"], flush=True)
save()
print("done", flush=True)
