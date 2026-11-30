"""Stage 4: the onsite d block of FeO's Wannier functions against the site multiplets.

One SCF of FeO (the cell of Stage 1.0, U = 4.3 eV) from a seed, then Wannier
functions on Fe d + O p for both channels, projection-only and minimised, with
and without the site symmetry, and the onsite block of each Fe read against
A1g + 2Eg. Usage:

    run_onsite.py b sym      # a1g seed, SCF under the seed's group (12 operations)
    run_onsite.py c sym      # eg'+ seed, SCF under the seed's group (4 operations)
    run_onsite.py c nosym    # eg'+ seed, nosym (the Stage 1.0 run)
    [--kmesh N]              # default 4
    [--froz E]               # top of the frozen window above E_F, eV, default 0.5
    [--fes]                  # Fe s functions beside Fe d and O p (18 functions)
    [--sites given]          # the atoms' own positions (default: the image nearest the origin)
    [--guide]                # engine_options guiding_centres=True
    [--quick]                # projection only with the site symmetry on, no isolated check

Writes onsite_<state>_<mode>_k<N>.json and .npz beside itself.
"""
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage1"))
from feo_common import feo, load_orbitals, seed_ns, trigonal_basis  # noqa: E402

from defuqumat.system.kpoints import KPoints  # noqa: E402
from defuqumat.system.symmetry import atom_mapping, cartesian_rotations  # noqa: E402
from defuqumat.units import RY_TO_EV  # noqa: E402
from defuqumat.wannier.interpolation import band_distance  # noqa: E402

args = sys.argv[1:]
kmesh = 4
if "--kmesh" in args:
    i = args.index("--kmesh")
    kmesh = int(args[i + 1])
    args = args[:i] + args[i + 2:]
froz = 0.5
if "--froz" in args:
    i = args.index("--froz")
    froz = float(args[i + 1])
    args = args[:i] + args[i + 2:]
fes = "--fes" in args
guide = "--guide" in args
quick = "--quick" in args
args = [a for a in args if a not in ("--fes", "--guide", "--quick")]
sites = "near"
if "--sites" in args:
    i = args.index("--sites")
    sites = args[i + 1]
    args = args[:i] + args[i + 2:]
state, mode = args[0], args[1]
tag = (f"{state}_{mode}_k{kmesh}_f{froz:g}" + ("_fes" if fes else "")
       + ("" if sites == "near" else "_given") + ("_guide" if guide else ""))
orb = load_orbitals()
vector = {"b": orb["a1g"], "c": orb["egp"]}[state]
T = trigonal_basis(orb)          # columns a1g, eg'+, eg'-, eg+, eg- in the code's harmonics
FE = (2, 3)                      # Fe1, Fe2 (0-based)
LAT = np.array([[0.5, 0.5, 1.0], [0.5, 1.0, 0.5], [1.0, 0.5, 0.5]])
ATOMS = [((0.25,) * 3, "p"), ((0.75,) * 3, "p"), ((0.0,) * 3, "s;d" if fes else "d"),
         ((0.5,) * 3, "s;d" if fes else "d")]


def nearest(f):
    """The lattice image of crystal position ``f`` nearest the origin (cartesian): the
    spread formula's Im ln M wraps for a centre far from it (Wannier90 does the same)."""
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    images = np.asarray(f) + shifts
    return images[np.argmin(np.linalg.norm(images @ LAT, axis=1))]


if sites == "near":
    order = [2, 3, 0, 1]                      # Fe1, Fe2, O1, O2: the d functions first
    PROJECTIONS = ["f=" + ",".join(f"{x:g}" for x in nearest(ATOMS[a][0])) + ":" + ATOMS[a][1]
                   for a in order]
else:
    PROJECTIONS = ["Fe1:s;d" if fes else "Fe1:d", "Fe2:s;d" if fes else "Fe2:d", "O:p"]
NWANN = 18 if fes else 16
out = {"state": state, "mode": mode, "kmesh": kmesh, "froz_above_ef_eV": froz, "fe_s": fes,
       "projections": PROJECTIONS, "runs": {}}
arrays = {}


def save():
    with open(os.path.join(HERE, f"onsite_{tag}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    np.savez(os.path.join(HERE, f"onsite_{tag}.npz"), **arrays)


base = feo(kmesh=(kmesh,) * 3, nosym=(mode == "nosym"))
seed = seed_ns(base, vector)
# the seed's group, from the same cell with symmetry on (nosym has none to reduce)
kept_calc = feo(kmesh=(kmesh,) * 3, nosym=False).with_seed_group(seed, 1e-6) if mode == "nosym" else None
calc = base if mode == "nosym" else base.with_seed_group(seed, 1e-6)
system = calc.system
group_in_force = system.symmetry_group(nosym=system.nosym)
parent = system.symmetry_group(parent=True)
kept = (kept_calc or calc).system.symmetry_group(nosym=False)
out["nsym_in_force"] = int(group_in_force.nsym)
out["nsym_parent"] = int(parent.nsym)
out["nsym_seed_group"] = int(kept.nsym)


def site_rotations(group, atom):
    rot = np.asarray(cartesian_rotations(system.cell, group))
    mapping = np.asarray(atom_mapping(system.cell, system.structure, group))
    proper = [r * np.sign(np.linalg.det(r)) for s, r in enumerate(rot) if mapping[s, atom] == atom]
    return proper


t0 = time.time()
result = calc.get_scf(starting_ns=seed, max_iterations=300)
ef = float(result.fermi_energy) * RY_TO_EV
out["scf"] = {"energy_Ry": float(result.total_energy), "iterations": int(result.iterations),
              "converged": bool(result.converged), "fermi_eV": ef, "wall_s": time.time() - t0,
              "nk": int(system.kpoints.nk)}
arrays["ns"] = np.asarray(result.ns)
print("scf", out["scf"], "nsym", out["nsym_in_force"], flush=True)
save()

# Bands off the mesh (and four mesh points), both channels, for the band distance.
rng = np.random.default_rng(7)
off = rng.random((12, 3))
mesh_pts = np.array([[0, 0, 0], [0.25, 0, 0], [0.25, 0.5, 0.75], [0.5, 0.5, 0.5]])
points = np.vstack([off, mesh_pts])
t0 = time.time()
bands = calc.get_bands(KPoints.from_crystal(points, np.full(len(points), 1.0 / len(points)),
                                            system.cell, precision=system.kpoints.precision),
                       nbnd=24, conv_thr=1e-10)
direct = np.asarray(bands.eigenvalues_by_spin) * RY_TO_EV        # (2, nk, 24)
out["bands_wall_s"] = time.time() - t0
arrays["direct_bands_eV"] = direct
print("bands", direct.shape, flush=True)


def _d_part(block):
    """The d functions of an s+d block, as a block of their own."""
    import dataclasses
    keep = [i for i, name in enumerate(block.labels) if name.split(":")[-1].startswith("d")]
    return dataclasses.replace(block, indices=tuple(block.indices[i] for i in keep),
                               labels=tuple(block.labels[i] for i in keep),
                               matrix=block.matrix[np.ix_(keep, keep)],
                               angular=block.angular[keep],
                               radial=tuple(block.radial[i] for i in keep))


def polar(a):
    """``A (A^H A)^(-1/2)`` by Newton's iteration, not the engine's SVD."""
    x = np.array(a, dtype=complex)
    for _ in range(200):
        new = 0.5 * (x + np.linalg.inv(x).conj().T)
        if np.abs(new - x).max() < 1e-15:
            return new
        x = new
    return x


def analyse(block, group_rot, kept_rot):
    h = block.matrix_ev
    res_parent = max(float(np.abs(block.rotated(r).matrix_ev - h).max()) for r in group_rot)
    res_kept = max(float(np.abs(block.rotated(r).matrix_ev - h).max()) for r in kept_rot)
    c = block.angular[:, 4:9]                       # (5 functions, 5 code harmonics)
    hc = c.T @ h @ c                                # the block on the code's harmonics
    tri = T.T @ hc @ T                              # a1g, eg'+, eg'-, eg+, eg-
    w = np.linalg.eigvalsh(0.5 * (h + h.conj().T))
    return {
        "eigenvalues_eV": w.tolist(),
        "gaps_eV": np.diff(w).tolist(),
        "residual_parent_group_eV": res_parent,
        "residual_seed_group_eV": res_kept,
        "trigonal_eV": tri.real.tolist(),
        "a1g_E_norm_eV": float(np.linalg.norm(tri[0, 1:])),
        "egp_traceless_eV": float(np.linalg.norm(tri[1:3, 1:3] - np.trace(tri[1:3, 1:3]) / 2 * np.eye(2))),
        "eg_traceless_eV": float(np.linalg.norm(tri[3:5, 3:5] - np.trace(tri[3:5, 3:5]) / 2 * np.eye(2))),
        "copies_block_eV": tri[1:3, 3:5].real.tolist(),
        "copies_singular_eV": np.linalg.svd(tri[1:3, 3:5], compute_uv=False).tolist(),
        "max_imag_eV": float(np.abs(h.imag).max()),
    }


rot = {a: (site_rotations(parent, a), site_rotations(kept, a)) for a in FE}
variants = [("proj", dict(num_iter=0, dis_num_iter=0)), ("min", dict(num_iter=200, dis_num_iter=400))]
if quick:
    variants = variants[:1]
if guide:
    variants = [(n, dict(o, guiding_centres=True)) for n, o in variants]
symflags = [True, False] if mode != "nosym" else [False]
if quick:
    symflags = symflags[:1]
out["guiding_centres"] = guide
blocks = {}
for spin in (0, 1):
    for vname, opts in variants:
        for symflag in symflags:
            key = f"s{spin}_{vname}_{'sym' if symflag else 'free'}"
            t0 = time.time()
            try:
                w = calc.get_wannier(NWANN, PROJECTIONS, spin=spin, num_bands=24,
                                     dis_win=(ef - 15.0, None), dis_froz=(ef - 15.0, ef + froz),
                                     symmetry=symflag, engine_options=opts)
            except Exception as error:
                out["runs"][key] = {"error": f"{type(error).__name__}: {error}",
                                    "trace": traceback.format_exc()[-2000:]}
                print(key, "FAILED", error, flush=True)
                save()
                continue
            interp = w.bands_ev(points)                                   # (nk, NWANN)
            d = direct[spin][:, 2:2 + NWANN]
            eta_off, eta_off_max = band_distance(d[:12], interp[:12], ef, nu=2.0)
            eta_mesh, _ = band_distance(d[12:], interp[12:], ef, nu=2.0)
            rec = {"nsym": int(w.nsym), "fallback": w.symmetry_fallback,
                   "converged": bool(w.converged), "iterations": int(w.iterations),
                   "omega_A2": w.spread_terms_angstrom2(),
                   "spreads_A2": w.spreads_angstrom2.tolist(),
                   "centres_A": w.centres_angstrom.tolist(),
                   "eta2_off_mesh_eV": eta_off, "eta2_max_off_mesh_eV": eta_off_max,
                   "eta2_mesh_points_eV": eta_mesh, "wall_s": time.time() - t0, "atoms": {}}
            for a in FE:
                block = w.onsite(a)
                if fes:
                    block = _d_part(block)
                blocks[(spin, vname, symflag, a)] = block
                arrays[f"{key}_atom{a}"] = block.matrix_ev
                rec["atoms"][str(a)] = {"labels": list(block.labels),
                                        **analyse(block, *rot[a])}
            out["runs"][key] = rec
            print(key, "nsym", w.nsym, "eta", round(eta_off, 4), "res parent/seed",
                  {a: (round(rec["atoms"][str(a)]["residual_parent_group_eV"], 5),
                       round(rec["atoms"][str(a)]["residual_seed_group_eV"], 5)) for a in FE},
                  "wall", round(rec["wall_s"]), flush=True)
            save()

# The antiferromagnetic partner: Fe1 in one channel against Fe2 in the other.
partner = {}
for (spin, vname, symflag, a), block in blocks.items():
    if a == 2 and (1 - spin, vname, symflag, 3) in blocks:
        other = blocks[(1 - spin, vname, symflag, 3)]
        partner[f"s{spin}_{vname}_{'sym' if symflag else 'free'}"] = float(
            np.abs(block.matrix_ev - other.matrix_ev).max())
out["afm_partner_difference_eV"] = partner
save()

# The direct projection: an isolated set by index (O 2s excluded), projection only, no
# disentanglement. The onsite block against the Loewdin projection built here from A and e.
for spin in ((0, 1) if not quick else ()):
    key = f"s{spin}_iso"
    try:
        if fes:
            continue
        w = calc.get_wannier(16, PROJECTIONS, spin=spin, num_bands=16, exclude_bands=[1, 2],
                             symmetry=False, engine_options=dict(num_iter=0))
    except Exception as error:
        out["runs"][key] = {"error": f"{type(error).__name__}: {error}"}
        save()
        continue
    amn = np.transpose(w.amn, (2, 0, 1))                                 # (nk, nb, nw)
    e = w.eigenvalues                                                     # (nk, nb), Ry
    hk = []
    smin = 1.0
    for k in range(len(e)):
        a = amn[k]
        smin = min(smin, float(np.linalg.svd(a, compute_uv=False).min()))
        o = polar(a)
        hk.append(o.conj().T @ np.diag(e[k]) @ o)
    h0 = np.mean(hk, axis=0) * RY_TO_EV                                   # H(R = 0)
    rec = {"atoms": {}, "smallest_singular_value_of_A": smin}
    for a in FE:
        block = w.onsite(a)
        idx = list(block.indices)
        rec["atoms"][str(a)] = {
            "onsite_vs_direct_eV": float(np.abs(block.matrix_ev - h0[np.ix_(idx, idx)]).max()),
            "eigenvalues_eV": block.eigenvalues_ev.tolist(),
        }
        for vname in ("proj", "min"):
            for symflag in symflags:
                other = blocks.get((spin, vname, symflag, a))
                if other is not None:
                    rec["atoms"][str(a)][f"vs_{vname}_{'sym' if symflag else 'free'}_eV"] = float(
                        np.abs(block.matrix_ev - other.matrix_ev).max())
        arrays[f"{key}_atom{a}"] = block.matrix_ev
    # The states of the Wannier step against the SCF's, on the mesh (nosym only: there the
    # SCF holds the whole mesh in the same order).
    if mode == "nosym":
        b = np.asarray(system.cell.k_to_cartesian(np.eye(3)))
        scf_frac = np.asarray(system.kpoints.coords) @ np.linalg.inv(b)
        scf_e = np.asarray(result.eigenvalues_by_spin)[spin]
        worst = 0.0
        for k, f in enumerate(w.kpoints):
            d = scf_frac - f
            hit = np.flatnonzero(np.abs(d - np.rint(d)).max(axis=1) < 1e-6)
            worst = max(worst, float(np.abs(w.eigenvalues[k] - scf_e[hit[0], 2:18]).max()))
        rec["wannier_states_vs_scf_Ry"] = worst
    out["runs"][key] = rec
    print(key, rec, flush=True)
    save()
save()
print("done", flush=True)
