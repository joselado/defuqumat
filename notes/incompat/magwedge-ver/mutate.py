"""Verifier: apply one mutation of the magnetic-wedge code (or several), or restore.

usage: mutate.py <name>[,<name>...]   apply, after checking each target string occurs once
       mutate.py list
The restore is `git checkout -- defuqumat/` in the worktree (run by hand after each test run).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MUTATIONS = {
    # the conductivity's anti-unitary image (the transpose) dropped
    "cond-transpose": ("defuqumat/response/conductivity.py",
                       "inter = wedge.average(inter, (-2, -1), _transposed)",
                       "inter = wedge.average(inter, (-2, -1))"),
    # SHG: A + iB over the anti-unitary half too
    "shg-sign": ("defuqumat/response/shg.py",
                 "+ 1j * group.average(imaginary, (2, 3, 4), lambda t: -t))",
                 "+ 1j * group.average(imaginary, (2, 3, 4)))"),
    # SHG: the magnetic split never taken in second_harmonic (the old real part per k)
    "shg-split-off": ("defuqumat/response/shg.py",
                      "split = group is not None and _magnetic(group)",
                      "split = False"),
    # SHG: B built from the conjugate coefficients
    "shg-B-conj": ("defuqumat/response/shg.py",
                   "_contracted(jnp.imag(first), jnp.imag(second), zv1, zv2, weight),",
                   "_contracted(-jnp.imag(first), -jnp.imag(second), zv1, zv2, weight),"),
    # SHG: the magnetic test always false
    "shg-magnetic-false": ("defuqumat/response/shg.py",
                           "return any(tuple(np.round(m, 8).ravel()) not in unitary",
                           "return False and any(tuple(np.round(m, 8).ravel()) not in unitary"),
    # STS: the time-reversal sign of the turned-back magnetization dropped
    "sts-trev": ("defuqumat/workflows/stm.py",
                 "* np.where(np.asarray(group.antiunitary)[keep], -1.0, 1.0))",
                 "* 1.0)"),
    # STS: det(R) dropped
    "sts-det": ("defuqumat/workflows/stm.py",
                "signs = (np.sign(np.linalg.det(rotations))",
                "signs = (1.0"),
    # STS: turned by R instead of R^T
    "sts-RT": ("defuqumat/workflows/stm.py",
               '"s,sji,jesp->iesp"', '"s,sij,jesp->iesp"'),
    # STS: the turn-back not called in run_sts
    "sts-call": ("defuqumat/workflows/stm.py",
                 "if channels.shape[0] == 4:", "if False:"),
    # STS: the tip images of the unitary half only (the old _tip_orbit)
    "sts-orbit": ("defuqumat/workflows/stm.py",
                  "keep = _spatial_operations(group)\n    rotations = np.asarray(group.crystal)[keep]",
                  "keep = ~np.asarray(group.antiunitary)\n    rotations = np.asarray(group.crystal)[keep]"),
    # the shift current's image taken odd (an injection current's)
    "shift-odd": ("defuqumat/response/photocurrent.py",
                  "return group.average(tensor, (1, 2, 3))",
                  "return group.average(tensor, (1, 2, 3), lambda t: -t)"),
    # the opt-in ignored: every caller passes a magnetic group
    "optin-off": ("defuqumat/system/wedge.py",
                  "if is_magnetic and not (scalar or magnetic):", "if False:"),
}

if __name__ == "__main__":
    if sys.argv[1] == "list":
        print(" ".join(MUTATIONS))
        raise SystemExit
    for name in sys.argv[1].split(","):
        path, old, new = MUTATIONS[name]
        file = ROOT / path
        text = file.read_text()
        assert text.count(old) == 1, (name, text.count(old))
        file.write_text(text.replace(old, new))
        print("applied", name, "to", path)
