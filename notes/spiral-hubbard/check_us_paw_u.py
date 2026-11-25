"""Scratch check: DFT+U on an ultrasoft/PAW spin spiral (O chain, U on O-2p).

stage 'self'   : SCF of the spiral, frozen total vs SCF total, chunked vs whole dE/dq
stage 'super'  : the quarter turn against the four-cell supercell with U, energy and ns
stage 'slope'  : dE/dq against two reconverged SCFs on the frozen sphere
"""
import sys, time
from pathlib import Path
import numpy as np
import jax.numpy as jnp

from defuqumat.forces.spiral import compute_spiral_gradient
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf import Calculation, run_scf
from defuqumat.system import build_system

ROOT = Path("/u/40/ladovj1/data/Documents/programs/claude/defuqumat")
GEN = ROOT / "tests" / "data" / "qe"
PSEUDO = ROOT / "tests" / "data" / "pseudo"
dataset, stage, kind = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "atomic")
SCF = dict(conv_thr=1e-11, mixing_beta=0.3, max_iterations=300)


def hub(text, labels):
    return text + f"HUBBARD {{{kind}}}\n" + "".join(f"U {l}-2p 4.0\n" for l in labels)


def system_of(text):
    s = build_system(parse_pw_input(text))
    return s, tuple(read_upf(PSEUDO / sp.pseudo_file) for sp in s.structure.species)


def spiral(q3=0.25):
    text = (GEN / f"o-chain-spiral-{dataset}.in").read_text().replace(
        "spiral_q(3) = 0.25", f"spiral_q(3) = {q3}")
    return hub(text, ["O"])


def electronic(r):
    return r.total_energy - r.energy_terms["ewald"]


t0 = time.time()
system, pseudos = system_of(spiral())
calc = Calculation(system, pseudos)
res = run_scf(system, pseudos, calculation=calc, **SCF)
print(f"[{dataset} {kind}] spiral SCF converged={res.converged} iters={res.iterations} "
      f"E={res.total_energy:.12f} E_U={res.energy_terms['hubbard']:.6e} "
      f"t={time.time()-t0:.0f}s", flush=True)
ns = np.asarray(res.ns)
print("ns shape", ns.shape, "max|ud|", np.abs(ns[1]).max(), "max|uu|", np.abs(ns[0]).max(), flush=True)

if stage == "self":
    whole = compute_spiral_gradient(calc, res, k_batch=None)
    chunk = compute_spiral_gradient(calc, res, k_batch=1)
    print(f"frozen-SCF whole {whole.total_energy-res.total_energy:.3e} "
          f"chunked {chunk.total_energy-res.total_energy:.3e}")
    print("grad whole  ", whole.gradient)
    print("grad chunked", chunk.gradient, "diff", np.abs(whole.gradient-chunk.gradient).max(), flush=True)

if stage == "slope":
    g = compute_spiral_gradient(calc, res, k_batch=None).gradient[2]
    print("dE/dq_z", g, flush=True)
    for delta in (0.02, 0.01):
        es = []
        for step in (+delta, -delta):
            q = np.asarray(system.spiral_q, dtype=float); q[2] += step
            moved = calc.at_spiral_q(jnp.asarray(q), rebuild_basis=False)
            r = run_scf(moved.system, pseudos, calculation=moved, **SCF)
            assert r.converged
            es.append(r.total_energy)
        d = (es[0]-es[1])/(2*delta)
        print(f"delta={delta}: central diff {d:.8e}  minus gradient {d-g:.3e}", flush=True)

if stage == "super":
    stext = hub((GEN / f"o-chain-90deg-{dataset}.in").read_text(), ["O1", "O2", "O3", "O4"])
    ssys, spse = system_of(stext)
    sres = run_scf(ssys, spse, **SCF)
    print(f"supercell converged={sres.converged} iters={sres.iterations} "
          f"E_U/4={sres.energy_terms['hubbard']/4:.6e} t={time.time()-t0:.0f}s")
    print(f"spiral - supercell/4 (no Ewald): {electronic(res) - electronic(sres)/4:.3e} Ry")
    print(f"E_U spiral - supercell/4: {res.energy_terms['hubbard'] - sres.energy_terms['hubbard']/4:.3e}")
    sns = np.asarray(sres.ns)
    print("supercell ns shape", sns.shape)
    # turned spiral ns on each of the four cells
    q = 0.25
    worst = 0.0
    for j in range(4):
        ph = np.exp(-2j*np.pi*q*j)
        exp = np.stack([ns[0, 0], ph*ns[1, 0], np.conj(ph)*ns[2, 0], ns[3, 0]])
        worst = max(worst, np.abs(sns[:, j] - exp).max())
    print(f"max |ns_super - turned ns_spiral| = {worst:.3e}")
    # the opposite sense, which must miss
    worst2 = 0.0
    for j in range(4):
        ph = np.exp(+2j*np.pi*q*j)
        exp = np.stack([ns[0, 0], ph*ns[1, 0], np.conj(ph)*ns[2, 0], ns[3, 0]])
        worst2 = max(worst2, np.abs(sns[:, j] - exp).max())
    print(f"opposite sense misses by {worst2:.3e}", flush=True)
