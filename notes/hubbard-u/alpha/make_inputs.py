"""Write the FeO inputs of the ALPHA check: a ground state with a marker U, a restart with ALPHA.

pw.x inputs carry startingpot/startingwfc = 'file' and diago_thr_init; the defuqumat ones do not
(the restart is ``starting_from`` there).
"""
import sys

HEAD = """ &control
    calculation = 'scf'
    prefix = 'feo'
    pseudo_dir = '{pseudo}'
 /
 &system
    ibrav=  0, celldm(1)=8.19, nat=  4, ntyp= 3,
    ecutwfc = 30.0, ecutrho = 240.0, nbnd=20,
    starting_magnetization(1)= 0.0,
    starting_magnetization(2)= 0.5,
    starting_magnetization(3)=-0.5,
    occupations='smearing', smearing='gauss', degauss=0.01,
    nspin=2,
    hubbard_occ(2,1) = 6.0d0
    hubbard_occ(3,1) = 6.0d0
 /
 &electrons
    mixing_mode = 'plain'
    mixing_beta = 0.3
    conv_thr =  1.0d-11
{restart} /
CELL_PARAMETERS {{alat}}
0.50 0.50 1.00
0.50 1.00 0.50
1.00 0.50 0.50
ATOMIC_SPECIES
 O    1.  O.pz-rrkjus.UPF
 Fe1  1.  Fe.pz-nd-rrkjus.UPF
 Fe2  1.  Fe.pz-nd-rrkjus.UPF
ATOMIC_POSITIONS {{crystal}}
 O   0.25 0.25 0.25
 O   0.75 0.75 0.75
 Fe1 0.0  0.0  0.0
 Fe2 0.5  0.5  0.5
K_POINTS {{automatic}}
2 2 2 0 0 0
HUBBARD {{atomic}}
U Fe1-3d 1.0d-8
U Fe2-3d 1.0d-8
{alpha}"""

RESTART = ("    startingpot = 'file'\n    startingwfc = 'file'\n"
           "    diago_thr_init = 1.0d-10\n")

pseudo = sys.argv[1]
for alpha in ("0.10", "-0.10"):
    tag = "a" + alpha.replace("-", "m").replace(".", "")
    for code, restart in (("pw", RESTART), ("dq", "")):
        text = HEAD.format(pseudo=pseudo, restart=restart,
                           alpha=f"ALPHA Fe1-3d {alpha}\n")
        open(f"{code}-{tag}.in", "w").write(text)
for code in ("pw", "dq"):
    open(f"{code}-gs.in", "w").write(HEAD.format(pseudo=pseudo, restart="", alpha=""))
