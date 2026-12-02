"""Apply one mutation to the worktree's package: mutate.py <root> <name>."""
from pathlib import Path
import sys

root, name = Path(sys.argv[1]), sys.argv[2]
cp = root / "defuqumat/response/chunked_phonon.py"
ch = root / "defuqumat/response/chunked.py"


def sub(path, old, new):
    s = path.read_text()
    assert s.count(old) == 1, (name, old[:60])
    path.write_text(s.replace(old, new))


if name == "pull-collinear":
    sub(cp, '''                return frozen_separable(moved, s, weights, eigenvalues,
                                        lambdas) + coupled''',
        '''                from defuqumat.forces.energy import (
                    _constraint_energy, _kinetic_energy, _projector_energies)
                rows = jnp.arange(s.shape[1])
                vkb = moved.projectors_at(rows)
                kinetic = _kinetic_energy(s, moved.kinetic[rows], weights)
                nonlocal_, _ = _projector_energies(
                    s, vkb, moved.projectors.dij, moved.projectors.qq, weights,
                    eigenvalues)
                norm = _constraint_energy(s, vkb, moved.projectors.qq, lambdas)
                return kinetic + nonlocal_ - norm + coupled''')
elif name == "shared-qq-transposed":
    sub(ch, '''            psi, vkb, moved.dvan_so, moved.qq_so, weights, eigenvalues)
        norm = _spinor_constraint_energy(psi, vkb, moved.qq_so, multipliers)''',
        '''            psi, vkb, moved.dvan_so, jnp.swapaxes(moved.qq_so, 0, 1), weights,
            eigenvalues)
        norm = _spinor_constraint_energy(psi, vkb, jnp.swapaxes(moved.qq_so, 0, 1),
                                         multipliers)''')
elif name == "shared-dvan-transposed":
    sub(ch, '''            psi, vkb, moved.dvan_so, moved.qq_so, weights, eigenvalues)''',
        '''            psi, vkb, jnp.swapaxes(moved.dvan_so, 0, 1), moved.qq_so, weights,
            eigenvalues)''')
elif name == "mixed-removed":
    sub(cp, '''            if moved.noncolin:
                # :func:`~defuqumat.response.phonon.overlap_derivatives`' spinor''',
        '''            if False:
                # :func:`~defuqumat.response.phonon.overlap_derivatives`' spinor''')
elif name == "mixed-transposed":
    sub(cp, '''                qq = jnp.asarray(moved.qq_so).astype(psi.dtype)''',
        '''                qq = jnp.swapaxes(jnp.asarray(moved.qq_so), 0, 1).astype(psi.dtype)''')
elif name == "mixed-scalar":
    sub(cp, '''                qq = jnp.asarray(moved.qq_so).astype(psi.dtype)''',
        '''                qq = (jnp.eye(2)[:, :, None, None]
                      * moved.projectors.qq[None, None]).astype(psi.dtype)''')
else:
    raise SystemExit(f"unknown mutation {name}")
print("mutated", name)
