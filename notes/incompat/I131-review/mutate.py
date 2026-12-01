"""I131 second read: mutations of the ns turn and the facade, against the fast tests.

Run from the worktree root. Each mutation is one exact text replacement in one
file; the file is restored from git after the run whatever happens. A mutation
"survives" when the fast tests below all pass with it in place.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
# The one-Python wrapper of this workstation (CLAUDE.local.md), from the environment.
PY1 = os.environ.get("PY1", "tools/local/py1.sh")
TESTS = ["tests/unit/test_anisotropy_hubbard.py",
         "tests/unit/test_calculator.py::test_the_force_theorem_forwards_an_ns_only_when_it_is_passed"]
AN = "defuqumat/workflows/anisotropy.py"
OR = "defuqumat/scf/orientation.py"
CA = "defuqumat/calculator.py"

MUTATIONS = {
    "M1 inverse sense of the turn (omega -> -omega)": (
        AN, "    return rotate_ns(np.asarray(ns), omega)",
        "    return rotate_ns(np.asarray(ns), -omega)"),
    "M2 rho's law U N U^dag in place of conj(U) N U^T": (
        OR, 'turned = np.einsum("su,uv...,tv->st...", np.conj(u), blocks, u)',
        'turned = np.einsum("su,uv...,tv->st...", u, blocks, np.conj(u))'),
    "M3 ns handed over unturned": (
        AN, "else _turned_ns(ns, density, direction))",
        "else np.asarray(ns))"),
    "M4a orbital indices transposed with the turn": (
        OR, 'turned = np.einsum("su,uv...,tv->st...", np.conj(u), blocks, u)',
        'turned = np.einsum("su,uv...,tv->st...", np.conj(u), blocks, u)'
        '.swapaxes(-1, -2)'),
    "M4b the turn also mixes the orbitals (a stand-in orbital rotation)": (
        OR, 'turned = np.einsum("su,uv...,tv->st...", np.conj(u), blocks, u)',
        'turned = np.einsum("su,uv...,tv->st...", np.conj(u), blocks, u)\n'
        '    _l = turned.shape[-1]; _k = np.zeros((_l, _l)); '
        '_k[0, 1], _k[1, 0] = float(np.linalg.norm(omega)), '
        '-float(np.linalg.norm(omega))\n'
        '    import scipy.linalg as _sl; _o = _sl.expm(_k)\n'
        '    turned = np.einsum("ab,st...bc,dc->st...ad", _o, turned, _o)'),
    "M5 axis read off the density replaced by z": (
        AN, "axis = None if density.shape[0] != 4 else _collinear_axis(density)",
        "axis = None"),
    "M6 the facade forwards the first leg's ns on its own": (
        CA, "        checked_leg_ns(forwarded, self.pseudos, pseudos)\n",
        "        forwarded.setdefault('ns', result.ns)\n"
        "        checked_leg_ns(forwarded, self.pseudos, pseudos)\n"),
    "M7 the facade's check of a passed ns removed (get_force_theorem)": (
        CA, "        checked_leg_ns(merged, self.pseudos, pseudos)\n", ""),
    "M8 the nosym refusal removed": (
        AN, "    if not system.nosym:\n        raise NotImplementedError(",
        "    if False:\n        raise NotImplementedError("),
    "M7b the facade's check of a passed ns removed (get_anisotropy)": (
        CA, "        checked_leg_ns(forwarded, self.pseudos, pseudos)\n", ""),
    "M9 the J/J0/alpha/beta refusal removed": (
        AN, "    if hubbard.full or extra:", "    if False:"),
    "M10 the orbital/tensor-moment constraint refusal removed": (
        AN, "    if hubbard.orbital_constraints or hubbard.tensor_moments:", "    if False:"),
    "M11 the ultrasoft/PAW refusal removed": (
        AN, "    if augmented:\n", "    if False:\n"),
    "M12 the spinor-shape refusal removed": (
        AN, "    if len(shape) != 4 or shape[0] != 4:", "    if False:"),
}


def run(label, path, old, new):
    target = ROOT / path
    text = target.read_text()
    if text.count(old) != 1:
        return f"{label}: NOT APPLIED (pattern found {text.count(old)} times)"
    target.write_text(text.replace(old, new))
    try:
        proc = subprocess.run(
            [PY1, "-m", "pytest", "-q", "-p", "no:cacheprovider", *TESTS],
            capture_output=True, text=True, env={**__import__("os").environ,
                                                 "PYTHONPATH": str(ROOT)})
        tail = [l for l in proc.stdout.splitlines() if "passed" in l or "failed" in l]
        failed = [l.split("::")[-1].split(" ")[0] for l in proc.stdout.splitlines()
                  if l.startswith("FAILED")]
        verdict = "SURVIVES" if proc.returncode == 0 else "killed"
        return f"{label}: {verdict}  [{tail[-1] if tail else proc.returncode}]  {failed[:4]}"
    finally:
        subprocess.run(["git", "checkout", "--", path], cwd=ROOT, check=True)


if __name__ == "__main__":
    only = sys.argv[1:]
    for label, (path, old, new) in MUTATIONS.items():
        if only and label.split()[0] not in only:
            continue
        print(run(label, path, old, new), flush=True)
    status = subprocess.run(["git", "status", "--short", "defuqumat"], cwd=ROOT,
                            capture_output=True, text=True).stdout
    print("tree after:", status or "clean")
