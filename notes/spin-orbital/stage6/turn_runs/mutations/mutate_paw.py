"""Mutations of the per-atom turn, each run against the fast tests (second read).

Each mutation is one text replacement in a copy of the package, in a mirror
directory beside the worktree's ``tests`` (a symlink), so the worktree itself
is never edited. A mutation is *killed* when the fast file fails. Run from the
worktree root:

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage6/review_turn/mutate.py MIRROR

The fast tests run are ``tests/unit/test_site_turn.py`` and, for the mixer
mutations, the fast part of ``tests/unit/test_mixing.py``.
"""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
MIRROR = Path(sys.argv[1]).resolve()

ST = "defuqumat/scf/site_turn.py"
DR = "defuqumat/scf/driver.py"
MX = "defuqumat/scf/mixing.py"

MUTATIONS = [
    ("T sign: cross(B, dm) in site_torques", ST,
     "cross = jnp.cross(delta, field, axis=0)", "cross = jnp.cross(field, delta, axis=0)"),
    ("TURN_SIGN = -1", ST, "TURN_SIGN = 1.0", "TURN_SIGN = -1.0"),
    ("gradient = +T in projected_gradient", ST,
     "gradient = (-TURN_SIGN * np.asarray", "gradient = (TURN_SIGN * np.asarray"),
    ("mask dropped in projected_gradient", ST,
     "active = update_mask(np.linalg.norm(moments, axis=1), previous_active, moment_min)",
     "active = np.ones(len(moments), dtype=bool)"),
    ("masked atom rows not frozen", ST, "        if not active[a]:\n", "        if False:\n"),
    ("common rotation not projected", ST,
     "    if common and active.any():", "    if False:"),
    ("turn about each own moment not projected", ST,
     "            if length > 0.0:", "            if False:"),
    ("mask hysteresis removed", ST,
     "                    lengths > MASK_HYSTERESIS * minimum)", "                    lengths >= minimum)"),
    ("halve rule back to no-fall", ST, '_halve_on = "overshoot"', '_halve_on = "no-fall"'),
    ("fallback step does not grow", ST,
     "length = max(self.first_step, 1.5 * self._largest(self.previous_step))",
     "length = self.first_step"),
    ("bound on the whole vector, not per atom", ST,
     "        largest = self._largest(step)\n", "        largest = float(np.linalg.norm(step))\n"),
    ("no forget on a change of the active set", ST,
     "                self._forget()\n", "                pass\n"),
    ("becsum turned at the wrong atom", ST,
     "rotation_matrices(omega_at[np.asarray(atoms)])",
     "rotation_matrices(omega_at[np.asarray(atoms)[::-1]])"),
    ("projection removed from the turn", ST,
     "        return rho + self.project(turned - rho)", "        return turned"),
    ("PAW share off", ST, "PAW_SHARE = True", "PAW_SHARE = False"),
    ("Hubbard share off", ST, "HUBBARD_SHARE = True", "HUBBARD_SHARE = False"),
    ("ligand share given to nobody (at_atoms -> eye)", ST,
     "            total = total + at_atoms @ atom_pairing_torques(pairing, self.nat, dtype)",
     "            total = total + atom_pairing_torques(pairing, self.nat, dtype)[:len(at_atoms)]"),
    ("omega at atoms read off the wrong axis", ST,
     "return np.asarray(self.weights.at_atoms).T @ np.asarray(omegas, dtype=float)",
     "return np.zeros((self.nat, 3))"),
    ("nosym guard removed", ST, "    if not system.nosym:\n", "    if False:\n"),
    ("plan's form in the driver (m_in -> 0)", DR,
     "            site_torques_now = site_turn.torques(\n                rho, rho_out, potential.v_scf,",
     "            site_torques_now = site_turn.torques(\n                0.0 * rho, rho_out, potential.v_scf,"),
    ("stop condition ignores the torque", DR,
     "            # the lean, so it can meet ``conv_thr`` with the angle still moving.\n"
     "            converged = False\n",
     "            # the lean, so it can meet ``conv_thr`` with the angle still moving.\n"
     "            pass\n"),
    ("history not turned (driver)", DR,
     "    mixer.rotate_history(turn_vector, turn_vector, refit=refit, isometry=False,\n"
     "                         keep_steps=True)\n",
     "    pass\n"),
    ("history refit=None, so dropped (driver)", DR,
     "    mixer.rotate_history(turn_vector, turn_vector, refit=refit, isometry=False,",
     "    mixer.rotate_history(turn_vector, turn_vector, refit=None, isometry=False,"),
    ("history: becsum blocks left unturned (driver)", DR,
     "        dens, blocks, ns_block = site_turn.turn(dens, blocks, ns_block, step)\n",
     "        dens, _, ns_block = site_turn.turn(dens, blocks, ns_block, step)\n"),
    ("Anderson refit skipped", MX,
     "            self._fits[:] = [np.asarray(refit(r)).ravel() for r in self._residuals]\n",
     "            pass\n"),
    ("Anderson Gram kept after a turn", MX,
     "        if self._fits or not isometry:\n            self._drop_gram()\n",
     "        if False:\n            self._drop_gram()\n"),
    ("Elk previous residual not turned", MX,
     "        self._previous = np.asarray(residual_transform(self._previous)).astype(\n"
     "            self._previous.dtype).reshape(self._previous.shape)\n",
     "        pass\n"),
    ("default torque stop absolute again", ST,
     "        return float(np.sqrt(float(conv_thr)))", "        return 1.0e-6"),
    ("Elk steps reset at a turn", MX,
     "        if not keep_steps or self._betas is None:\n",
     "        if True:\n"),
]


def mirror():
    if MIRROR.exists():
        shutil.rmtree(MIRROR)
    MIRROR.mkdir(parents=True)
    shutil.copytree(ROOT / "defuqumat", MIRROR / "defuqumat",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (MIRROR / "tests").symlink_to(ROOT / "tests")
    shutil.copy(ROOT / "pyproject.toml", MIRROR / "pyproject.toml")


def run(files):
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "-m", "not slow", "-q", "-x",
         "-p", "no:cacheprovider", *files],
        cwd=MIRROR, capture_output=True, text=True,
        env={**__import__("os").environ, "PYTHONPATH": str(MIRROR)})
    tail = [line for line in out.stdout.splitlines() if line.strip()][-1:]
    return out.returncode, (tail[0] if tail else out.stderr[-300:])


def main():
    mirror()
    where = subprocess.run([sys.executable, "-c", "import defuqumat; print(defuqumat.__file__)"],
                           cwd=MIRROR, capture_output=True, text=True,
                           env={**__import__("os").environ, "PYTHONPATH": str(MIRROR)})
    print("imports", where.stdout.strip(), flush=True)
    assert str(MIRROR) in where.stdout
    files = ["tests/unit/test_site_turn.py", "tests/unit/test_site_turn_wiring.py", "tests/unit/test_mixing.py"]
    code, tail = run(files)
    print(f"{'baseline':55s} rc={code}  {tail}", flush=True)
    assert code == 0
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    for name, path, old, new in [m for m in MUTATIONS if m[0] in ('PAW share off', 'ligand share given to nobody (at_atoms -> eye)')]:
        source = (ROOT / path).read_text()
        assert source.count(old) == 1, (name, source.count(old))
        target = MIRROR / path
        target.write_text(source.replace(old, new))
        code, tail = run(files)
        target.write_text(source)
        verdict = "KILLED" if code != 0 else "SURVIVED"
        print(f"{name:55s} {verdict:8s} {tail}", flush=True)


if __name__ == "__main__":
    main()
