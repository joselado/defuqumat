"""P207 probe check: that the ultrasoft and PAW cells of probe_augmented.py are different Hamiltonians.

Usage: check_paw.py <worktree> <harness dir>
"""
import sys
sys.path.insert(0, sys.argv[2])
import common
root = common.setup(sys.argv[1])
import numpy as np
from defuqumat.workflows.nscf import fixed_density_hamiltonians
for ds in ("Si.pbe-n-rrkjus_psl.0.1.UPF", "Si.pbe-n-kjpaw_psl.0.1.UPF"):
    text = open(sys.argv[2] + "/probe_augmented.py").read().split('TEXT = f"""')[1].split('"""')[0].replace("{DATASET}", ds)
    calc, system, pseudos = common.calculation_of(root, text)
    becsum = calc.starting_becsum() if calc.is_paw else ()
    (h,) = fixed_density_hamiltonians(calc, calc.starting_density(), becsum=becsum)
    print(ds, "is_paw", calc.is_paw, "pseudo", pseudos[0].__class__.__name__, getattr(pseudos[0], "is_paw", None),
          "coefficients sum", float(np.abs(np.asarray(h.coefficients)).sum()), "qq sum", float(np.abs(np.asarray(h.projectors.qq)).sum()))
    if calc.is_paw:
        import jax.numpy as jnp
        zero = tuple(jnp.zeros_like(jnp.asarray(b)) for b in becsum)
        (hz,) = fixed_density_hamiltonians(calc, calc.starting_density(), becsum=zero)
        for label, ham in (("starting becsum", h), ("becsum zeroed", hz)):
            (m, s, _), = common.dense_blocks(ham, 1, overlap=True)[:1]
            print(ds, label, "lowest generalised levels k=0",
                  np.round(common.eig(m, s)[0][:5], 6).tolist())
