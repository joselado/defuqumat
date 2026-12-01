"""Write davidson_proto.py: the package's solver with a deciding mask and a residual check at the exit."""
from pathlib import Path
REPO = Path("/u/40/ladovj1/data/Documents/programs/claude/defuqumat")
src = (REPO / "defuqumat/solvers/davidson.py").read_text()

def sub(old, new, count=1):
    global src
    assert src.count(old) == count, (old, src.count(old))
    src = src.replace(old, new)

sub("""    return_steps: bool = False,
    return_finite: bool = False,
):
    \"\"\"The ``nbnd`` lowest eigenpairs at k-point ``ik``, iteratively.""",
"""    return_steps: bool = False,
    return_finite: bool = False,
    decide=None,
    rthr=None,
):
    \"\"\"The ``nbnd`` lowest eigenpairs at k-point ``ik``, iteratively.""")
sub("""    eta = tangent_width(ethr)
    gamma_only = hamiltonian.gamma_only""",
"""    eta = tangent_width(ethr if decide is None else jnp.where(decide, ethr, 0.0))
    gamma_only = hamiltonian.gamma_only""")
sub("""        return (energies, coefficients, sbec, settled,
                jnp.sum(jnp.logical_not(settled)), jnp.all(settled))""",
"""        if decide is not None:
            passed = jnp.all(settled | ~decide)

            def check():
                evc, hevc = ritz(coefficients, psi, hpsi, live)
                residual = hevc - energies[:, None].astype(dtype) * evc
                rn = jnp.sqrt(jnp.sum(jnp.abs(residual) ** 2, axis=1))
                return settled & ((rn < rthr) | ~decide)

            settled = jax.lax.cond(passed, check, lambda: settled)
            return (energies, coefficients, sbec, settled,
                    jnp.sum(jnp.logical_not(settled)), jnp.all(settled | ~decide))
        return (energies, coefficients, sbec, settled,
                jnp.sum(jnp.logical_not(settled)), jnp.all(settled))""")
sub("""        out += (final[13], final[12])""",
"""        out += (final[13], final[12] if decide is None
                else jnp.sum(jnp.logical_not(final[11]) & decide))""")
Path(__file__).with_name("davidson_proto.py").write_text(src)
print("written")
