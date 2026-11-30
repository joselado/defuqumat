"""F: images of a spinor ns against the average, with t_rev operations."""
import sys, os
from types import SimpleNamespace
import numpy as np
import jax.numpy as jnp
import defuqumat
print("defuqumat:", defuqumat.__file__)
from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system
from defuqumat.system.symmetry import magnetic_symmetries
from defuqumat.hubbard.occupations import build_ns_symmetry
W = 5
PAIR = """&control
 calculation = 'scf'
/
&system
 ibrav = 0, celldm(1) = 8.19, nat = 2, ntyp = 1, ecutwfc = 20,
 occupations = 'smearing', degauss = 0.02
/
&electrons
/
CELL_PARAMETERS {alat}
0.50 0.50 1.00
0.50 1.00 0.50
1.00 0.50 0.50
ATOMIC_SPECIES
 Fe 55.8 Fe.upf
ATOMIC_POSITIONS {crystal}
 Fe  0.21  0.21  0.21
 Fe -0.21 -0.21 -0.21
K_POINTS automatic
 2 2 2 0 0 0
"""
pair = build_system(parse_pw_input(PAIR))
axis = np.ones(3) / np.sqrt(3)
group = magnetic_symmetries(pair.cell, pair.structure, pair.symmetry_group(parent=True), np.array([axis, -axis]))
setup = SimpleNamespace(types=[0, 0], atoms=[0, 1], noncolin=True, species=[SimpleNamespace(l=2)],
                        nslot=2, ldmx=W, ldims=[W, W])
sym = build_ns_symmetry(setup, pair.cell, pair.structure, group)
rng = np.random.default_rng(2)
x = rng.normal(size=(2, 2, 2, W, W)) + 1j * rng.normal(size=(2, 2, 2, W, W))
x = x + np.conj(np.einsum("stnab->tsnba", x))
ns = x.reshape(4, 2, W, W)
images = np.asarray(sym.images(ns))
avg = np.asarray(sym.apply(jnp.asarray(ns)))
print("nsym", group.nsym, "t_rev", int(group.t_rev_array().sum()))
print("mean of the images against apply (random Hermitian spinor ns):", float(np.abs(images.mean(0) - avg).max()))
inv = np.asarray(sym.images(avg))
print("each image of the averaged ns against itself, worst:", float(np.abs(inv - avg[None]).max()))
# identity operation returns ns
ident = next(s for s in range(group.nsym) if np.array_equal(np.array(group.rotations[s]), np.eye(3, dtype=int)))
print("image under the identity against ns:", float(np.abs(images[ident] - ns).max()))
