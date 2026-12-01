import sys, numpy as np, jax.numpy as jnp
import defuqumat; print(defuqumat.__file__)
from defuqumat.pseudo import read_upf
from defuqumat.pseudo.formfactors import projector_form_factors, atomic_form_factors, atomic_charge_of_g, local_potential_of_g, core_charge_of_g
from defuqumat.pseudo.augmentation import radial_augmentation_transforms
b = np.array([[1.0, -1/np.sqrt(3), 0], [0, 2/np.sqrt(3), 0], [0, 0, 0.15]]) * 1.06
m = np.array([(i, j, k) for i in range(-8, 9) for j in range(-8, 9) for k in range(-40, 41)])
q = np.sqrt(((m @ b) ** 2).sum(1)); q = q[q < 15.5]
out = {}
for name in ("Pt.pbe-n-kjpaw_psl.0.1.UPF", "O.pbe-kjpaw.UPF"):
    p = read_upf("tests/data/pseudo/" + name)
    out[name[:2] + "beta"] = projector_form_factors(p, q, 1268.0)
    out[name[:2] + "chi"] = atomic_form_factors(p, q, 1268.0)
    out[name[:2] + "rhoat"] = atomic_charge_of_g(p, q, 1268.0)
    out[name[:2] + "vloc"] = local_potential_of_g(p, q, 1268.0)
    out[name[:2] + "qrad"] = radial_augmentation_transforms(p, q, 1268.0, 2 * p.lmax + 1)
    if p.has_nlcc: out[name[:2] + "rhoc"] = core_charge_of_g(p, q, 1268.0)
np.savez(sys.argv[1], **{k: np.asarray(v) for k, v in out.items()})
