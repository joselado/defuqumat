"""Review of Stage 4: the claims of RECORD.md that can be recomputed here.

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage4/review_checks/check_d_record.py

A  _hr.dat against wannier90.x: 7.0e-6 eV, H_28(-1,1,0) = -2.224461, 2.32 eV transposed
B  the magnet: where the small singular value of A sits, and the interpolation on the mesh
C  the saved FeO blocks (no SCF): doublets, the a1g singlet with the right and the wrong signs,
   the partner, the residual through rotated, the shift of the levels
D  the Slater integrals of the record
E  a trial site far from the origin, with and without guiding_centres
"""
import os
import sys
import warnings

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__)
from defuqumat.units import BOHR_TO_ANGSTROM, RY_TO_EV
from defuqumat.wannier import files
from defuqumat.wannier.onsite import OnsiteBlock, angular_expansion, radial_keys, function_names
from defuqumat.wannier.projections import ParsedProjection

np.set_printoptions(precision=6, suppress=True, linewidth=170)
HERE = os.path.dirname(os.path.abspath(__file__))
STAGE4 = os.path.join(HERE, "..")
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
DATA = os.path.join(ROOT, "tests", "data", "wannier")
PSEUDO = os.path.join(ROOT, "tests", "data", "pseudo")

print("\n=== A. _hr.dat against wannier90.x ===")
from defuqumat.wannier.engine import EngineOptions, absolute_u_opt, kmesh_get, run_engine
from defuqumat.wannier.interpolation import wannier_hamiltonian
text = open(os.path.join(DATA, "si", "si.win")).read().lower()
rows = [line for line in text.split("begin unit_cell_cart")[1].split("end unit_cell_cart")[0].split("\n")
        if line.strip() and line.strip() != "bohr"]
at = np.array([[float(x) for x in line.split()] for line in rows])
lines = text.split("begin kpoints")[1].split("end kpoints")[0].split("\n")
kpt = np.array([[float(x) for x in line.split()[:3]] for line in lines if line.strip()])
kmesh = kmesh_get(kpt.T, 2.0 * np.pi * np.linalg.inv(at * BOHR_TO_ANGSTROM).T)
mmn = files.read_mmn(os.path.join(DATA, "si", "si.mmn.gz"), 12, 64, kmesh.nnlist, kmesh.nncell)
amn = files.read_amn(os.path.join(DATA, "si", "si.amn.gz"), 12, 64, 8)
eig = files.read_eig(os.path.join(DATA, "si", "si.eig"), 12, 64)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    r = run_engine(mmn, amn, eig, kmesh, 8, EngineOptions(dis_win_max=17.0, dis_froz_max=6.4, num_iter=200, conv_window=3))
v = np.einsum("bwk,wnk->kbn", absolute_u_opt(r), r.u_matrix)
irvec, ndegen, hr = wannier_hamiltonian(v, eig.T, kpt, (4, 4, 4), at)
ib, nb, hb = files.read_hr(os.path.join(DATA, "si", "si_hr.dat.gz"))
rr = int(np.flatnonzero((ib == [-1, 1, 0]).all(axis=1))[0])
print("   R-vectors and degeneracies equal:", bool((irvec == ib).all() and (ndegen == nb).all()))
print("   max |ours - Wannier90| =", np.abs(hr - hb).max(), "eV (record 7.0e-6, bound 3e-5)")
print("   H_28(-1,1,0): ours", hr[rr, 1, 7].real, " Wannier90", hb[rr, 1, 7].real, "; H_82:", hb[rr, 7, 1].real)
print("   ours against Wannier90 transposed:", np.abs(hr - np.swapaxes(hb, 1, 2)).max(), "eV (record 2.32)")

print("\n=== C. the saved FeO blocks of the recommended recipe ===")
sys.path.insert(0, os.path.join(STAGE4, "..", "stage1"))
from feo_common import load_orbitals
from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system
from defuqumat.system.symmetry import atom_mapping, cartesian_rotations
a1g = load_orbitals()["a1g"]
print("   the a1g vector of Stage 1 in the code's harmonics:", np.round(a1g, 5))
system = build_system(parse_pw_input(open(os.path.join(ROOT, "docs/figures/dft-plus-u_feo/feo.in")).read()))
group = system.symmetry_group(parent=True)
rot = np.asarray(cartesian_rotations(system.cell, group))
mapping = np.asarray(atom_mapping(system.cell, system.structure, group))
cart = [ParsedProjection(site_frac=np.zeros(3), l=2, m=mr, z_axis=np.array([0.0, 0, 1]),
                         x_axis=np.array([1.0, 0, 0]), radial=1, zona=1.0) for mr in range(1, 6)]


def block(h_ev):
    return OnsiteBlock(atom=0, symbol="Fe", spin=None, indices=tuple(range(5)), labels=function_names(cart),
                       matrix=h_ev / RY_TO_EV, angular=angular_expansion(cart), radial=radial_keys(cart))


for tag in ("onsite_b_sym_k4_f2_fes", "onsite_c_sym_k4_f2_fes"):
    z = np.load(os.path.join(STAGE4, tag + ".npz"))
    print(f"   --- {tag}")
    for variant in ("proj_sym", "proj_free"):
        worst = dict(res=0.0, doublet=0.0, a1g=0.0, a1g_wrong=1e9, imag=0.0)
        for spin in (0, 1):
            for atom in (2, 3):
                h = z[f"s{spin}_{variant}_atom{atom}"]
                b = block(h)
                site = [r_ * np.sign(np.linalg.det(r_)) for s, r_ in enumerate(rot) if mapping[s, atom] == atom]
                worst["res"] = max(worst["res"], max(np.abs(b.rotated(r_).matrix_ev - h).max() for r_ in site))
                lev = b.eigenvalues_ev
                worst["doublet"] = max(worst["doublet"], sorted(np.diff(lev))[1])
                c = b.angular[:, 4:9]
                hc = c.T @ h @ c
                worst["a1g"] = max(worst["a1g"], np.linalg.norm(hc @ a1g - (a1g @ hc @ a1g) * a1g))
                hw = h                                   # the signs of the m = 1 pair forgotten
                worst["a1g_wrong"] = min(worst["a1g_wrong"], np.linalg.norm(hw @ a1g - (a1g @ hw @ a1g) * a1g))
                worst["imag"] = max(worst["imag"], np.abs(h.imag).max())
                if variant == "proj_sym" and tag.startswith("onsite_b"):
                    print(f"      spin {spin} atom {atom}: levels {np.round(lev, 4)}  ({len(site)} site operations)")
        partner = max(np.abs(z[f"s0_{variant}_atom2"] - z[f"s1_{variant}_atom3"]).max(),
                      np.abs(z[f"s1_{variant}_atom2"] - z[f"s0_{variant}_atom3"]).max())
        print(f"      {variant}: residual under D3d through rotated {worst['res']:.2e} eV; second smallest gap "
              f"{worst['doublet']:.2e} eV; a1g singlet {worst['a1g']:.2e} eV; the same with the signs forgotten "
              f"(smallest) {worst['a1g_wrong']:.3f} eV; partner {partner:.2e} eV; max |Im| {worst['imag']:.1e} eV")
z = np.load(os.path.join(STAGE4, "onsite_b_sym_k4_f2_fes.npz"))
for spin, atom, name in ((0, 2, "majority"), (0, 3, "minority")):
    lp = np.linalg.eigvalsh(z[f"s{spin}_proj_sym_atom{atom}"])
    lm = np.linalg.eigvalsh(z[f"s{spin}_min_sym_atom{atom}"])
    print(f"   {name} Fe, levels proj {np.round(lp, 3)}, min sym {np.round(lm, 3)}, largest shift {np.abs(lp - lm).max():.3f} eV")
z05 = np.load(os.path.join(STAGE4, "onsite_b_sym_k4_f0.5.npz"))
for spin, atom, name in ((0, 2, "majority"), (0, 3, "minority")):
    print(f"   {name} Fe, d block: |s + d + p frozen to 2 eV - d + p frozen to 0.5 eV| =",
          round(float(np.abs(z[f"s{spin}_proj_sym_atom{atom}"] - z05[f"s{spin}_proj_sym_atom{atom}"]).max()), 4), "eV")

print("\n=== D. the Slater integrals ===")
try:
    from defuqumat.hubbard.yukawa import manifold_radial, screening_length, slater_set
    from defuqumat.pseudo.upf import read_upf
    rad = manifold_radial(read_upf(os.path.join(PSEUDO, "Ni.rel-pbe-spn-kjpaw_psl.1.0.0.UPF")), 3, 2)
    f = np.asarray(slater_set(rad, 2, screening_length(rad, 6.0 / RY_TO_EV))) * RY_TO_EV
    print("   F0, F2, F4 (eV):", np.round(f, 3), " record: 6.000, 8.624, 6.296")
except Exception as error:
    print("   could not run:", type(error).__name__, str(error)[:200])

print("\n=== B and E. the magnet ===")
from defuqumat import Calculator
calc = Calculator.from_keywords(
    lattice="fcc", a=5.398, pseudos={"Si": "Si.pz-vbc.UPF"},
    atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))], pseudo_dir=PSEUDO,
    ecut=163.3, kmesh=(3, 3, 3), spin="collinear", smearing=0.1, nbands=12,
    announce=False, hubbard={"U": {"Si-3p": 2.0}},
    qe={"system": {"nosym": True, "starting_magnetization(1)": 0.5, "tot_magnetization": 0.4}})
result = calc.get_scf(conv_thr=1e-10)
e_scf = np.asarray(result.eigenvalues_by_spin)
w = calc.get_wannier(8, ["Si:sp3"], spin=0, num_bands=8, engine_options=dict(num_iter=0))
amn = np.transpose(w.amn, (2, 0, 1))
sv = np.array([np.linalg.svd(a, compute_uv=False) for a in amn])
k = int(np.argmin(sv[:, -1]))
b = np.asarray(calc.system.cell.k_to_cartesian(np.eye(3)))
frac = np.asarray(calc.system.kpoints.coords) @ np.linalg.inv(b)
d = frac - w.kpoints[k]
row = int(np.flatnonzero(np.abs(d - np.rint(d)).max(axis=1) < 1e-6)[0])
print("   B: smallest singular value of A:", sv[k, -1], "at k =", w.kpoints[k], "; the next one there:", sv[k, -2])
print("      number of k-points with a singular value below 1e-3:", int((sv[:, -1] < 1e-3).sum()), "of", len(sv))
print("      SCF levels 7 to 10 at that k (eV):", np.round(e_scf[0][row, 6:10] * RY_TO_EV, 4))
print("      interpolation on the mesh against the set's own eigenvalues:",
      np.abs(w.bands_ev(w.kpoints) - w.eigenvalues * RY_TO_EV).max(), "eV (8 functions, isolated by index)")
BONDS = ["f=0.125,0.125,0.125:s", "f=0.125,0.125,-0.375:s", "f=0.125,-0.375,0.125:s", "f=-0.375,0.125,0.125:s"]
wb = calc.get_wannier(4, BONDS, spin=0, engine_options=dict(num_iter=50))
print("      the same for the four bond functions:", np.abs(wb.bands_ev(wb.kpoints) - wb.eigenvalues * RY_TO_EV).max(),
      "eV (record 8e-14)")

print("   E: the second atom at its own site, and at the image (1.25, 1.25, 1.25)")
for name, lines_, opts in (
        ("own site          ", ["f=0,0,0:sp3", "f=0.25,0.25,0.25:sp3"], dict(num_iter=0)),
        ("far image         ", ["f=0,0,0:sp3", "f=1.25,1.25,1.25:sp3"], dict(num_iter=0)),
        ("far image, guiding", ["f=0,0,0:sp3", "f=1.25,1.25,1.25:sp3"], dict(num_iter=0, guiding_centres=True))):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ww = calc.get_wannier(8, lines_, spin=0, num_bands=8, engine_options=opts)
        cen = ww.centres_angstrom[4:] @ np.linalg.inv(ww.lattice * BOHR_TO_ANGSTROM)
        print(f"      {name}: spreads of atom 1 (A^2) {np.round(ww.spreads_angstrom2[4:], 3)}; centre of its first "
              f"function (crystal) {np.round(cen[0], 3)}; cells {ww.function_cells[4].tolist()}; "
              f"onsite levels (eV) {np.round(ww.onsite(1).eigenvalues_ev, 4)}")
    except Exception as error:
        print(f"      {name}: {type(error).__name__}: {str(error)[:150]}")
