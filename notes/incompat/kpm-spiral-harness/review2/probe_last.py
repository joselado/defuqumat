"""Second read, probe 6: is the lelfield guard reachable (spiral and plain), does the meta-GGA
guard fire with tau given, and is the DOS variate unbiased on a q /= 0 spiral at one interval."""
import sys
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import defuqumat

print("defuqumat:", defuqumat.__file__)
ROOT = Path(defuqumat.__file__).resolve().parents[1] / "tests"
sys.path.insert(0, str(ROOT / "unit"))
import test_kpm_spiral as fast  # noqa: E402

from defuqumat.kpm import conductivity, dos, traces  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402


def attempt(name, call):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = call()
        print(f"[RAN ] {name}: returned {type(out).__name__}", flush=True)
        return out
    except Exception as error:  # noqa: BLE001
        print(f"[{type(error).__name__}] {name}: {str(error)[:200]}", flush=True)
        return None


kw = dict(n_moments=8, fermi_energy=0.0)


def with_field(text):
    return (text.replace("calculation = 'scf'", "calculation = 'scf'\n    lelfield = .true.")
            .replace("mixing_beta = 0.3", "mixing_beta = 0.3\n    efield_cart(3) = 0.001")
            .replace("occupations = 'smearing', smearing = 'gaussian', degauss = 0.10",
                     "occupations = 'fixed'").replace("    nbnd = 8\n", ""))


for name, text in (("spiral c2", with_field(fast._text(*fast.CELLS["c2"]))),
                   ("plain noncollinear h2", with_field(fast._text(*fast.CELLS["h2-plain"])))):
    calc = attempt(f"build lelfield {name}", lambda text=text: fast._from_text(text))
    if calc is None:
        continue
    field = getattr(calc, "berry_field", None)
    print(f"     spiral {calc.spiral}; berry_field set {field is not None};"
          f" active {getattr(field, 'active', None)}")
    d = calc.starting_density()
    (h,) = fixed_density_hamiltonians(calc, d)
    print("     fixed_density_hamiltonians: h.berry is None ->", h.berry is None)
    attempt(f"lelfield {name} run_kpm_dos", lambda: dos.run_kpm_dos(
        calc.system, calc.pseudos, d, calculation=calc, trace="exact", control_variate=False, **kw))
    attempt(f"lelfield {name} run_kpm_conductivity", lambda: conductivity.run_kpm_conductivity(
        calc.system, calc.pseudos, d, calculation=calc, n_moments=8, n_random=1, fermi_energy=0.0,
        control_variate=False))
    jax.clear_caches()

c2 = fast._text(*fast.CELLS["c2"])
meta = attempt("build tb09 kubler spiral", lambda: fast._from_text(c2.replace(
    "noncolin = .true.", "noncolin = .true.\n    input_dft = 'tb09'\n    noncollinear_gga = 'kubler'")))
if meta is not None:
    d = meta.starting_density()
    for shape_name, tau in (("zeros like the density", jnp.zeros_like(d)),
                            ("zeros (1, grid)", jnp.zeros_like(d[:1])),
                            ("zeros (2, grid)", jnp.zeros_like(d[:2]))):
        attempt(f"tb09 spiral run_kpm_dos, tau = {shape_name}", lambda tau=tau: dos.run_kpm_dos(
            meta.system, meta.pseudos, d, calculation=meta, trace="exact", control_variate=False,
            tau=tau, **kw))
jax.clear_caches()

# the DOS variate on a q /= 0 spiral with projectors, one interval for every seed
si, sid, sih, _ = fast._cell("si2")
weights = np.asarray(si.system.kpoints.weights)
spectra = fast._dense(si, sih)
low = min(e[0] for e, _ in spectra)
high = max(e[-1] for e, _ in spectra)
centre, half, n, r = 0.5 * (low + high), 0.51 * (high - low), 24, 4
ref = fast._trace_reference(spectra, weights, centre, half, n)
for variate in (False, True):
    means = []
    for seed in range(16):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            samples = dos.kpm_moments((sih,), weights, centre, half, n, n_random=r, seed=seed,
                                      trace="stochastic", k_batch=1)
            if variate:
                samples = samples + dos.variate_corrections(
                    si, (sih,), weights, centre, half, n, r, seed, "stochastic", -0.2 + 1.0,
                    dos.FILTER_DEGREE)
        means.append(np.asarray(samples)[0].mean(axis=0) - ref)
    means = np.array(means)
    err = means.std(axis=0, ddof=1) / np.sqrt(len(means))
    z = np.abs(means.mean(axis=0)) / np.maximum(err, 1e-300)
    print(f"DOS variate={variate}: mu_0 {ref[0]:.1f}; rms standard error of the mean {np.sqrt((err[1:] ** 2).mean()):.3e};"
          f" max |mean - exact| {np.max(np.abs(means.mean(axis=0))):.3e};"
          f" |dev|/stderr max {z[1:].max():.2f} rms {np.sqrt((z[1:] ** 2).mean()):.2f} over {n - 1} moments")
