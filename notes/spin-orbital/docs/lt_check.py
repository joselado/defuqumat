"""The snippet of the spin-model page, section on the exchange from one state, and the FM energy."""
import time
import warnings

import numpy as np

import defuqumat
print("# defuqumat from", defuqumat.__file__, flush=True)
t0 = time.time()

print("# ---- snippet 1", flush=True)
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV
from defuqumat.hubbard import seed_occupations
from defuqumat.hubbard.orbitals import complete_orbitals

bohr = 0.529177210903          # angstrom


def feo4(second):
    """FeO on a 4x4x4 mesh, the second iron at starting_magnetization = second."""
    return Calculator.from_keywords(
        lattice=8.19 * bohr * np.array([[0.5, 0.5, 1.0], [0.5, 1.0, 0.5], [1.0, 0.5, 0.5]]),
        atoms=[("O", (0.25,) * 3), ("O", (0.75,) * 3), ("Fe1", (0, 0, 0)), ("Fe2", (0.5,) * 3)],
        pseudos={"O": "O.pz-rrkjus.UPF", "Fe1": "Fe.pz-nd-rrkjus.UPF",
                 "Fe2": "Fe.pz-nd-rrkjus.UPF"}, pseudo_dir="tests/data/pseudo",
        ecut=30.0 * RY_TO_EV, ecutrho=240.0 * RY_TO_EV, kmesh=(4, 4, 4), nbands=20,
        smearing=0.01 * RY_TO_EV, spin="collinear", hubbard={"U": {"Fe1-3d": 4.3, "Fe2-3d": 4.3}},
        qe={"system": {"starting_magnetization(2)": 0.5, "starting_magnetization(3)": second,
                       "hubbard_occ(2,1)": 6.0, "hubbard_occ(3,1)": 6.0},
            "electrons": {"mixing_mode": "plain", "mixing_beta": 0.3, "conv_thr": 1e-9}})


a1g = np.array([0, 1, 1, 0, -1]) / np.sqrt(3)       # -(xy + yz + zx)/sqrt3


def minority_in_a1g(calc):
    return seed_occupations(calc.calculation, {
        atom: (np.ones(5), [1, 0, 0, 0, 0], complete_orbitals(a1g)) for atom in (2, 3)})


afm = feo4(-0.5)
afm = afm.with_seed_group(minority_in_a1g(afm))
scf = afm.get_scf(starting_ns=minority_in_a1g(afm))
print(f"# scf {scf.total_energy:.10f} Ry, {scf.iterations} it, {time.time() - t0:.0f} s", flush=True)
t1 = time.time()
ef = scf.fermi_energy * RY_TO_EV
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    ex = afm.get_exchange(18, ["Fe1:s;d", "Fe2:s;d", "O:p"], num_bands=24,
                          dis_win=(ef - 15.0, None), dis_froz=(ef - 15.0, ef + 2.0),
                          engine_options=dict(guiding_centres=True))
    exo = afm.get_exchange(18, ["Fe1:s;d", "Fe2:s;d", "O:p"], num_bands=24, vertex="onsite",
                          dis_win=(ef - 15.0, None), dis_froz=(ef - 15.0, ef + 2.0),
                          engine_options=dict(guiding_centres=True))
for w in caught:
    print("# warning:", str(w.message), flush=True)
print(f"# exchange {time.time() - t1:.0f} s", flush=True)
mev = RY_TO_EV * 1e3
print(f"vertex {ex.vertex}, eta_2 {np.round(ex.band_distance, 4).tolist()} eV")
for length, mean, spread, rows in ex.shells()[:2]:
    values = sorted({(a, b, round(j * mev, 3)) for a, b, r, v, l, j, f in rows})
    print(f"{length * bohr:.3f} A:", values)
print(f"J'_12(0) = {ex.jq_mesh_mev[0, 0, 1].real:+.2f} meV")
lt = ex.luttinger_tisza()
print(lt)


print("# ---- L point", flush=True)
s = np.array([1.0, -1.0])
for name, r in (("bond", ex), ("onsite", exo)):
    for q in ([0, 0, 0], [0.5, 0, 0.5], [0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0.5, 0.5]):
        j = r.jq([q])[0] * mev
        w, v = np.linalg.eigh(j)
        print(name, q, "eig", np.round(w, 3).tolist(), "vec of max", np.round(v[:, -1], 3).tolist(),
              "s.J.s/2 per Fe", round(float((s @ j @ s).real) / 2, 3), flush=True)
# the sign pattern of q = (1/2, 0, 1/2) with the vector (-1, +1), in cubic coordinates
A = np.array([[0.5, 0.5, 1.0], [0.5, 1.0, 0.5], [1.0, 0.5, 0.5]])
tau = {0: np.zeros(3), 1: np.array([0.5, 0.5, 0.5])}
sites = []
for R in np.ndindex(4, 4, 4):
    R = np.array(R) - 2
    for a, vec in ((0, -1.0), (1, 1.0)):
        sign = vec * np.cos(2 * np.pi * (np.array([0.5, 0, 0.5]) @ R))
        sites.append(((R + tau[a]) @ A, sign))
for n in ([1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]):
    n = np.array(n, float)
    groups = {}
    for r, sg in sites:
        groups.setdefault(round(float(r @ n) * 2) / 2, set()).add(round(sg))
    print("diagonal", n, "planes uniform:", all(len(v) == 1 for v in groups.values()),
          "signs by plane:", [sorted(groups[k])[0] for k in sorted(groups)][:6])
