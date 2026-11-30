"""The cell of Stage 0: the two-oxygen chain of P193 and P195, PAW PBE with a U.

It is ``tests/data/qe/o2-chain-spiral-us.in`` with two changes, the cell that
``notes/incompat/spiral-at-rows-harness/identity.py`` calls ``paw-pbe+U-ortho``
(the regime P195 measured): the dataset ``O.pz-rrkjus.UPF`` becomes
``O.pbe-kjpaw.UPF``, and the card ``HUBBARD {ortho-atomic} / U O-2p 4.0`` is
appended. Stage 0 adds, where a run needs them and nowhere else:

* ``spiral_q(3)``, moved from 0.25 to the wavevector of the run;
* ``constrained_magnetization = 'atomic fsm direction'`` with ``lambda = 0.02``
  (P187's value) and a ``STARTING_MOMENTS`` card, one row per atom;
* the collinear cells of measurement 3: the same two atoms at ``nspin = 2``
  (no ``noncolin``, no ``spiral_q``), in the primitive cell (``1 1 4``) and in
  the cell doubled along the chain (four atoms, ``1 1 2``), with the moments set
  by ``starting_magnetization`` of two or four species of the same dataset.

Atom A is at (0, 0, 0.7) bohr and atom B at (3, 1, 2.9) bohr; the chain period is
5.2 bohr. Every script here prints ``defuqumat.__file__`` first.
"""

from __future__ import annotations

import resource
import time
from pathlib import Path

import numpy as np

import defuqumat

print("defuqumat:", defuqumat.__file__, flush=True)

from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

ROOT = Path(defuqumat.__file__).resolve().parents[1]
QE = ROOT / "tests" / "data" / "qe"
PSEUDO = ROOT / "tests" / "data" / "pseudo"
HERE = Path(__file__).resolve().parent

C = 5.2
TAU_A = np.array([0.0, 0.0, 0.7])
TAU_B = np.array([3.0, 1.0, 2.9])
#: (tau_B - tau_A)_z in crystal units of the chain period
DTAU = (TAU_B[2] - TAU_A[2]) / C

BASE = ((QE / "o2-chain-spiral-us.in").read_text()
        .replace("O.pz-rrkjus.UPF", "O.pbe-kjpaw.UPF")
        + "HUBBARD {ortho-atomic}\nU O-2p 4.0\n")
assert "O.pbe-kjpaw.UPF" in BASE and "spiral_q(3) = 0.25" in BASE


def spiral_text(q3=0.25, constrained=False, penalty=0.02):
    text = BASE.replace("spiral_q(3) = 0.25", f"spiral_q(3) = {q3!r}")
    if constrained:
        text = text.replace(
            "    nosym = .true.\n",
            "    nosym = .true.\n"
            "    constrained_magnetization = 'atomic fsm direction'\n"
            f"    lambda = {penalty}\n")
        assert "atomic fsm direction" in text
    return text


def rows_card(rows):
    rows = np.asarray(rows, dtype=float).reshape(-1, 3)
    return "STARTING_MOMENTS\n" + "".join(
        f"  {x:.10f} {y:.10f} {z:.10f}\n" for x, y, z in rows)


def in_plane(length, angle_deg):
    a = np.radians(angle_deg)
    return np.array([length * np.cos(a), length * np.sin(a), 0.0])


def build(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return system, pseudos


def spiral(q3=0.25, rows=None, penalty=0.02):
    """The spiral at ``q = q3 b3``; held by the direction constraint when ``rows``."""
    if rows is None:
        return build(spiral_text(q3))
    return build(spiral_text(q3, constrained=True, penalty=penalty) + rows_card(rows))


def collinear_text(cells, signs, kz):
    """The chain at ``nspin = 2``: ``cells`` cells along z, one species per atom.

    ``signs`` is one +1/-1 per atom, cell-major (index ``2 j + a``). The k-grid is
    ``1 1 kz`` unshifted, the folding of the spiral's ``1 1 4`` for
    ``cells = 1`` (kz = 4) and ``cells = 2`` (kz = 2).
    """
    nat = 2 * cells
    assert len(signs) == nat
    species = "".join(f" O{i + 1}  16.0  O.pbe-kjpaw.UPF\n" for i in range(nat))
    positions = "".join(
        f" O{2 * j + a + 1} {x:.10f} {y:.10f} {z + C * j:.10f}\n"
        for j in range(cells) for a, (x, y, z) in enumerate((TAU_A, TAU_B)))
    magnet = "".join(f"    starting_magnetization({i + 1}) = {0.6 * s:+.1f}\n"
                     for i, s in enumerate(signs))
    hubbard = "HUBBARD {ortho-atomic}\n" + "".join(
        f"U O{i + 1}-2p 4.0\n" for i in range(nat))
    return f""" &control
    calculation = 'scf'
 /
 &system
    ibrav = 6, celldm(1) = 9.0, celldm(3) = {cells * C / 9.0:.14f},
    nat = {nat}, ntyp = {nat},
    ecutwfc = 25.0, ecutrho = 200.0,
    occupations = 'smearing', smearing = 'gaussian', degauss = 0.10
    nspin = 2
    nosym = .true.
{magnet}    nbnd = {10 * cells}
 /
 &electrons
    mixing_beta = 0.3
    conv_thr = 1e-10
 /
ATOMIC_SPECIES
{species}ATOMIC_POSITIONS bohr
{positions}K_POINTS {{automatic}}
 1 1 {kz} 0 0 0
{hubbard}"""


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def angles(result):
    """In-plane angles (degrees) of the site moments, and their lengths."""
    m = np.asarray(result.site_moments, dtype=float)
    return np.degrees(np.arctan2(m[:, 1], m[:, 0])), np.linalg.norm(m, axis=1), m


def charge(result, system):
    """The electrons in the stored density: what the continuation guard reads."""
    import jax.numpy as jnp
    from defuqumat.scf.continuation import spin_components
    rho, _ = spin_components(jnp.asarray(result.density), int(result.nspin_mag))
    return float(jnp.sum(rho)) * float(system.cell.volume) / rho.size


def occupations(result):
    """Each atom's occupation eigenvalues, the label of the DFT+U solution."""
    try:
        values = result.hubbard_eigenvalues
    except Exception as error:  # noqa: BLE001
        return f"n/a ({error})"
    return {int(k): np.round(np.asarray(v, dtype=float).reshape(-1), 4).tolist()
            for k, v in values.items()}


def summary(tag, result, seconds, system=None):
    ang, length, m = angles(result)
    terms = result.energy_terms or {}
    last = result.history[-1] if result.history else {}
    line = (f"[{tag}] converged={result.converged} it={result.iterations} "
            f"E={result.total_energy:.10f} E-Eewald={result.total_energy - terms.get('ewald', 0.0):.10f} "
            f"angles={np.round(ang, 4).tolist()} |m|={np.round(length, 5).tolist()} "
            f"mz={np.round(m[:, 2], 6).tolist()} dr2={last.get('accuracy', float('nan')):.2e} "
            f"becsum={last.get('becsum_accuracy') or float('nan'):.2e} "
            f"{seconds:.0f}s peakRSS={peak_mb():.0f}MB")
    print(line, flush=True)
    extra = f" charge {charge(result, system):.8f}" if system is not None else ""
    print(f"    occupation eigenvalues {occupations(result)}{extra}", flush=True)
    return line


#: The held runs: Elk's mixer, as the per-atom field needs, conv_thr 1e-10, and
#: no becsum stop (with the U the becsum change stalls near 5e-6 while dr2 is
#: 1e-12; diag_adaptive.log).
HELD = dict(conv_thr=1e-10, mixing_mode="adaptive", mixing_beta=0.05, max_iterations=800)


def lower_branch(q3, phi_deg, run_scf):
    """The free spiral at q3 (Anderson), then B held at phi_deg from it.

    The free run lands on the symmetric solution; Elk's mixer leaves it, even
    at zero field, for a lower one (diag_adaptive.log, 17.6 mRy at q = 0). The
    held run is where the branch changes, so it gets 800 iterations, and a
    chain of warm starts begins only from a converged one.
    """
    system, pseudos = spiral(q3)
    with Clock() as c:
        free = run_scf(system, pseudos, conv_thr=1e-10, max_iterations=200)
    summary(f"free q={q3}", free, c.seconds, system)
    m0 = float(np.mean(angles(free)[1]))
    system, pseudos = spiral(q3, rows=[in_plane(m0, 0.0), in_plane(m0, phi_deg)])
    with Clock() as c:
        held = run_scf(system, pseudos, starting_from=free, **HELD)
    summary(f"branch q={q3} phi={phi_deg}", held, c.seconds, system)
    return held, m0, system, pseudos


class Clock:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *exc):
        self.seconds = time.time() - self.t
