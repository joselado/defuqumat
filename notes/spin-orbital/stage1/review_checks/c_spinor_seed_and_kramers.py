"""C: the spinor branch of a vector seed, and a complex seed in a nonmagnetic spinor run."""
import sys, os, warnings
import numpy as np
import jax.numpy as jnp
import defuqumat
print("defuqumat:", defuqumat.__file__)
from defuqumat import Calculator
from defuqumat.hubbard.occupations import seed_occupations, occupation_matrix, spinor_ns_components
from defuqumat.hubbard.orbitals import (OrbitalBasis, complete_orbitals, orbital_order,
                                        seed_operations, seed_residual, ns_channel_blocks)
from defuqumat.projwfc.angular_momentum import orbital_matrices
from defuqumat.scf.driver import _warn_if_the_ns_seed_is_not_symmetric

WT = sys.argv[1]
PSEUDO = os.path.join(WT, "tests/data/pseudo")
NI = open(os.path.join(WT, "notes/qe-writer/inputs/ni-ldau-noncol.in")).read()
W = 5
def spinor_ns(states):
    states = np.asarray(states, dtype=complex)
    nb = states.shape[0]
    return np.asarray(occupation_matrix(
        jnp.eye(2 * W, dtype=complex)[None], jnp.asarray(states)[None, None],
        jnp.ones((1, 1, nb)), jnp.arange(2 * W).reshape(1, 2, W),
        jnp.ones((1, W), dtype=bool)))

c = np.zeros(W, complex); c[1], c[2] = -1 / np.sqrt(2), -1j / np.sqrt(2)   # (xz + i yz)/sqrt2, L_z = +1
lz = orbital_matrices(2)[2]
print("<L_z> of c:", np.real(c.conj() @ lz @ c))

calc = Calculator.from_text(NI, PSEUDO, announce=False)
cal = calc.calculation
print("magnetic Ni: nsym", cal.symmetries.nsym, "t_rev", int(np.sum(cal.symmetries.t_rev_array())),
      "kramers", cal.hubbard_symmetry.kramers if cal.hubbard_symmetry is not None else None)
orbs = complete_orbitals(c)
ns = np.asarray(seed_occupations(cal, {0: ([1.0] * 5, [1.0, 0, 0, 0, 0], orbs)}))
# explicit states: five orbitals in spin up, c in spin down (moment along +z)
states = [np.concatenate([np.eye(W)[m], np.zeros(W)]) for m in range(W)] + [np.concatenate([np.zeros(W), c])]
ref = spinor_ns(np.array(states))
print("seed_occupations (spinor, complex orbital) against occupation_matrix of the states:",
      float(np.abs(ns - ref).max()))
# the other transpose
states_c = [np.concatenate([np.eye(W)[m], np.zeros(W)]) for m in range(W)] + [np.concatenate([np.zeros(W), c.conj()])]
print("   against the conjugated orbital:", float(np.abs(ns - spinor_ns(np.array(states_c))).max()))
blocks = ns_channel_blocks(ns, cal.hubbard, 0)
print("axis", blocks["axis"], " Tr(L_z rho_min) =", float(np.real(np.trace(lz @ blocks["minority"].T))),
      " Tr(L_z rho_maj) =", float(np.real(np.trace(lz @ blocks["majority"].T))))
basis = OrbitalBasis.from_calculation(cal)
print("multiplets:", [(m.dimension, m.copies, m.kind) for m in basis.multiplets[0]], "g_L", basis.g_l[0])
order = orbital_order(ns, cal.hubbard, basis)[0]
k = basis.doublets(0)[0]
print("tau minority", order["minority"].tau[k], "tau majority", order["majority"].tau[k])
print("seed residual under the magnetic group:", seed_residual(cal, ns))
keys = seed_operations(cal, ns)
print("seed operations kept:", len(keys))

# nonmagnetic spinor
NM = NI.replace("starting_magnetization(1) = 0.5", "starting_magnetization(1) = 0.0")
calc0 = Calculator.from_text(NM, PSEUDO, announce=False)
cal0 = calc0.calculation
hs = cal0.hubbard_symmetry
print("nonmagnetic spinor Ni: nsym", cal0.symmetries.nsym, "kramers", None if hs is None else hs.kramers,
      "nk", calc0.system.kpoints.nk)
ns0 = np.asarray(seed_occupations(cal0, {0: ([1.0], [1.0], c[:, None])}))
basis0 = OrbitalBasis.from_calculation(cal0, reference={0: np.diag([1.0, 0, 0, 1.0, 0])})
print("multiplets:", [(m.dimension, m.copies, m.kind) for m in basis0.multiplets[0]])
o0 = orbital_order(ns0, cal0.hubbard, basis0)[0]
print("channels", list(o0), {ch: {kk: tuple(round(x, 3) for x in t) for kk, t in o0[ch].tau.items()} for ch in o0})
print("residual under the full group:", seed_residual(cal0, ns0))
keys0 = seed_operations(cal0, ns0)
print("kept operations:", len(keys0))
child = calc0.with_seed_group(ns0)
cc = child.calculation
print("child: nsym", cc.symmetries.nsym, "kramers", cc.hubbard_symmetry.kramers if cc.hubbard_symmetry is not None else None,
      "nk", child.system.kpoints.nk)
ns1 = np.asarray(seed_occupations(cc, {0: ([1.0], [1.0], c[:, None])}))
print("seed rebuilt on the child equals:", float(np.abs(ns1 - ns0).max()))
print("residual of the seed under the child's average:", seed_residual(cc, ns1))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    _warn_if_the_ns_seed_is_not_symmetric(cc, ns1)
print("warns on the child:", [str(w.message)[:200] for w in caught])
fin = np.asarray(cc.finish_occupation_matrix(ns1))
of = orbital_order(fin, cc.hubbard, basis0)[0]
print("after the first average, tau:", {ch: {kk: tuple(round(x, 3) for x in t) for kk, t in of[ch].tau.items()} for ch in of})
