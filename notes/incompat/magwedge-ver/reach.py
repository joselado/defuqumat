"""Verifier, no SCF: can an input reach a magnetic group whose time reversal comes with a translation?

Three cells, all noncollinear with spin-orbit coupling and one species, the moments from a
STARTING_MOMENTS card (the one route that gives two atoms of one species opposite moments):

  bcc-afm   bcc Fe in its conventional cubic cell, +z at the corner and -z at the centre:
            the antiferromagnet whose sublattices the half translation (1/2,1/2,1/2) exchanges,
            so T{E|t} would be a symmetry.
  rutile    a rutile-type cell (Fe at 0 and (1/2,1/2,1/2), "F" at +-(u,u,0) and
            (1/2+-u, 1/2-+u, 1/2)), +z and -z: an altermagnet, whose sublattices
            {C4z|(1/2,1/2,1/2)} exchanges, so the anti-unitary operations carry a fractional
            translation and rotations of their own.
The hcp cell with the moment along x (hcpni-x-scf.log) is the third case: anti-unitary
operations with a fractional translation and rotations the unitary half does not have.
"""
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat.io.pwin import parse_pw_input
from defuqumat.response import shg
from defuqumat.system.builder import build_system
from defuqumat.system.symmetry import find_symmetries, is_supercell
from defuqumat.system.wedge import wedge_group
from defuqumat.workflows.stm import _spatial_operations

HEAD = """&control
   calculation = 'scf'
/
&system
   ibrav = {ibrav}, celldm(1) = {a}, {extra} nat = {nat}, ntyp = {ntyp},
   noncolin = .true., lspinorb = .true., ecutwfc = 25.0, ecutrho = 200.0,
   occupations = 'smearing', smearing = 'mv', degauss = 0.02,
   starting_magnetization(1) = 0.5
/
&electrons
/
ATOMIC_SPECIES
{species}
ATOMIC_POSITIONS crystal
{positions}
K_POINTS automatic
4 4 4 0 0 0
STARTING_MOMENTS
{moments}
"""
u = 0.305
cells = {
    "bcc-afm": dict(ibrav=1, a=5.42, extra="", nat=2, ntyp=1,
                    species="Fe 55.845 Fe.rel-pbe-spn-rrkjus_psl.0.2.1.UPF",
                    positions="Fe 0.0 0.0 0.0\nFe 0.5 0.5 0.5",
                    moments="0.0 0.0 0.5\n0.0 0.0 -0.5"),
    "rutile": dict(ibrav=6, a=9.0, extra="celldm(3) = 0.68,", nat=6, ntyp=2,
                   species="Fe 55.845 Fe.rel-pbe-spn-rrkjus_psl.0.2.1.UPF\n"
                           "O 15.999 O.rel-pbe-n-rrkjus_psl.1.0.0.UPF",
                   positions=f"Fe 0.0 0.0 0.0\nFe 0.5 0.5 0.5\nO {u} {u} 0.0\nO {-u} {-u} 0.0\n"
                             f"O {0.5 + u} {0.5 - u} 0.5\nO {0.5 - u} {0.5 + u} 0.5",
                   moments="0.0 0.0 0.5\n0.0 0.0 -0.5\n0.0 0.0 0.0\n0.0 0.0 0.0\n"
                           "0.0 0.0 0.0\n0.0 0.0 0.0"),
}
for name, spec in cells.items():
    system = build_system(parse_pw_input(HEAD.format(**spec)))
    structural = find_symmetries(system.cell, system.structure)
    sym = system.symmetry_group()
    t_rev = np.asarray(sym.t_rev_array())
    shifts = np.asarray(sym.translations).reshape(-1, 3)
    fractional = np.any(np.abs(shifts - np.rint(shifts)) > 1e-6, axis=1)
    print(f"{name}: supercell {is_supercell(system.cell, system.structure)}, structural "
          f"operations {structural.nsym}, magnetic {len(t_rev)}, t_rev {int(t_rev.sum())}, "
          f"anti-unitary with a fractional translation {int(np.sum(fractional & (t_rev == 1)))}, "
          f"wedge nk {system.kpoints.nk}")
    rotations = [tuple(np.asarray(r).ravel()) for r in sym.rotation_array()]
    print(f"   distinct rotations {len(set(rotations))} of {len(rotations)} operations")
    group = wedge_group(system, quantity="probe", magnetic=True)
    if group is not None:
        print(f"   wedge group {group.order}, anti {int(group.antiunitary.sum())}, "
              f"shg._magnetic {shg._magnetic(group)}, spatial operations "
              f"{len(_spatial_operations(group))}")
    for r, t, a in zip(sym.rotation_array(), shifts, t_rev):
        if a:
            r = np.asarray(r, float)
            print(f"   anti-unitary: det {int(round(np.linalg.det(r)))}, trace "
                  f"{int(round(np.trace(r)))}, translation {np.round(t, 4)}")

# pt-soc.in (item 6): does any plane of fcc Pt avoid the augmentation spheres?
from defuqumat.pseudo.upf import read_upf
from defuqumat.workflows.transport import _augmentation_radius, _refuse_an_augmented_plane

ROOT = Path(defuqumat.__file__).resolve().parents[1]
pt = build_system(parse_pw_input((ROOT / "tests" / "data" / "qe" / "pt-soc.in").read_text()))
pseudos = tuple(read_upf(ROOT / "tests" / "data" / "pseudo" / s.pseudo_file)
                for s in pt.structure.species)
print(f"pt-soc: augmentation radius {_augmentation_radius(pseudos):.3f} bohr")
for axis in range(3):
    passing = []
    for height in np.linspace(0.0, 0.5, 51):
        try:
            _refuse_an_augmented_plane(pt, pseudos, axis, [height], "probe")
            passing.append(round(float(height), 3))
        except NotImplementedError:
            pass
    print(f"   axis {axis}: heights in [0, 0.5] that pass: {passing}")
