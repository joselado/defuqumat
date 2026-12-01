"""Mutation run of the fast tests of tests/unit/test_cutoff_2d.py.

Usage: python mutants.py <scratch worktree of iso-2d>   (one python, through py1.sh)
Each mutant is one exact replacement in one file of that worktree; the file is restored
with `git checkout` after the run. The tests run in a child pytest with PYTHONPATH set
to the scratch worktree and the working directory there, so the mutant is what imports.
"""
import os
import subprocess
import sys
from pathlib import Path

WT = Path(sys.argv[1]).resolve()
MUTANTS = [
    ("A0 none (baseline)", None, None, None),
    ("A1 analytic Ewald stress keeps the G=0 sdewald", "defuqumat/stress/analytic.py",
     "        sdewald = -jnp.sum(sewald)\n",
     "        sdewald = TPI * E2 / (4.0 * alpha) * (charge / volume) ** 2 - jnp.sum(sewald)\n"),
    ("A2 analytic Hartree stress uncut", "defuqumat/stress/analytic.py",
     "    weight = jnp.abs(rho_g) ** 2 * inverse * v\n",
     "    weight = jnp.abs(rho_g) ** 2 * inverse\n"),
    ("A3 analytic local stress, long range uncut", "defuqumat/stress/analytic.py",
     "-FPI / volume * charge[:, None] * E2 * v[None, :]",
     "-FPI / volume * charge[:, None] * E2"),
    ("A4 analytic force_ew uncut", "defuqumat/forces/analytic.py",
     "        screened = screened * cutoff_factor(gcart, ewald.cutoff_lz)\n",
     "        screened = screened\n"),
    ("A5 factor without the cosine (positive control)", "defuqumat/scf/cutoff2d.py",
     "jnp.cos(gcart[..., 2] * lz)", "jnp.cos(gcart[..., 2] * lz * 0.0)"),
    ("A6 lz = c instead of c/2", "defuqumat/scf/cutoff2d.py",
     "    return 0.5 * float(np.asarray(cell.at)[2, 2])",
     "    return 1.0 * float(np.asarray(cell.at)[2, 2])"),
    ("A7 at_strain builds an uncut vloc", "defuqumat/scf/driver.py",
     "        vloc_species = species_local_potential(\n            self.pseudos, cell, dense, self.cutoff_lz)",
     "        vloc_species = species_local_potential(\n            self.pseudos, cell, dense, None)"),
    ("A8 cut Ewald energy drops the gamma factor", "defuqumat/scf/ewald.py",
     "    total = factor * jnp.sum(\n        jnp.real(rho[1:]",
     "    total = jnp.sum(\n        jnp.real(rho[1:]"),
    ("A9 run_absorption guard removed", "defuqumat/workflows/tddft.py",
     "    refuse_cutoff_2d(\n        system, 'the optical spectrum",
     "    (lambda *a: None)(\n        system, 'the optical spectrum"),
    ("A10 facade allowlist guard off", "defuqumat/calculator.py",
     "    cutoff_refuses = name not in CUTOFF_2D_AWARE\n",
     "    cutoff_refuses = False\n"),
    ("A11 Sternheimer guard off", "defuqumat/response/sternheimer.py",
     "    if not cutoff_2d_ok:\n        refuse_cutoff_2d(",
     "    if False:\n        refuse_cutoff_2d("),
    ("A12 ultracell guard removed", "defuqumat/ultracell/driver.py",
     "    refuse_cutoff_2d(\n        system, 'the ultracell',",
     "    (lambda *a: None)(\n        system, 'the ultracell',"),
    ("A13 analytic local stress keeps the 3D tail in dvloc", "defuqumat/stress/analytic.py",
     "    return _dvloc_kernel(jnp.atleast_1d(q), r, weights, short, 0.0, omega)",
     "    return _dvloc_kernel(jnp.atleast_1d(q), r, weights, short, float(pseudo.z_valence), omega)"),
    ("A14 the stress-side beta applied to every pair", "defuqumat/stress/analytic.py",
     "    inplane = jnp.zeros((3, 3), dtype=gcart.dtype).at[:2, :2].set(1.0)",
     "    inplane = jnp.ones((3, 3), dtype=gcart.dtype)"),
    ("A15 the lz bound removed", "defuqumat/scf/cutoff2d.py",
     "    if lz > _LZ_MAX_FRACTION * float(at[2, 2]):", "    if False:"),
    ("A16 run_spin_susceptibility guard removed", "defuqumat/workflows/magnons.py",
     "    refuse_cutoff_2d(\n        system, 'the transverse spin susceptibility',",
     "    (lambda *a: None)(\n        system, 'the transverse spin susceptibility',"),
]

env = dict(os.environ, PYTHONPATH=str(WT), JAX_PLATFORMS="cpu", DEFUQUMAT_QE_ROOT="/u/40/ladovj1/data/Documents/programs/claude/defuqumat/quantum_espresso/qe-7.5-ReleasePack/qe-7.5")
for name, rel, old, new in MUTANTS:
    if rel is not None:
        path = WT / rel
        text = path.read_text()
        assert text.count(old) == 1, (name, text.count(old))
        path.write_text(text.replace(old, new))
    try:
        run = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-m", "not slow", "-x", "-p", "no:cacheprovider",
             "tests/unit/test_cutoff_2d.py"],
            cwd=WT, env=env, capture_output=True, text=True)
        tail = [l for l in run.stdout.splitlines() if l.strip()][-1]
        failed = [l for l in run.stdout.splitlines() if l.startswith("FAILED")]
        verdict = "survives" if run.returncode == 0 else "killed"
        print(f"{name}: {verdict} ({tail}) {failed[:1]}", flush=True)
    finally:
        if rel is not None:
            subprocess.run(["git", "checkout", "--", rel], cwd=WT, check=True)
