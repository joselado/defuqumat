"""Second read, probe 4: real meta-GGA and lelfield spirals at the door, the result object of the
local-axis PDOS, and run_kpm_conductivity end to end on a q /= 0 spiral with projectors
(stochastic with the variate against the exact trace)."""
import sys
import traceback
import warnings
from pathlib import Path

import jax
import numpy as np

import defuqumat

print("defuqumat:", defuqumat.__file__)
ROOT = Path(defuqumat.__file__).resolve().parents[1] / "tests"
sys.path.insert(0, str(ROOT / "unit"))
import test_kpm_spiral as fast  # noqa: E402

from defuqumat.kpm import conductivity, dos, traces  # noqa: E402


def attempt(name, call):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = call()
        print(f"[RAN ] {name}: returned {type(out).__name__}", flush=True)
        return out
    except Exception as error:  # noqa: BLE001
        print(f"[{type(error).__name__}] {name}: {str(error)[:260]}", flush=True)
        return None


kw = dict(n_moments=8, fermi_energy=0.0)
c2 = fast._text(*fast.CELLS["c2"])
cases = {
    "tb09-kubler": c2.replace("noncolin = .true.",
                              "noncolin = .true.\n    input_dft = 'tb09'\n    noncollinear_gga = 'kubler'"),
    "lelfield": c2.replace("calculation = 'scf'", "calculation = 'scf'\n    lelfield = .true.")
    .replace("mixing_beta = 0.3", "mixing_beta = 0.3\n    efield_cart(3) = 0.001")
    .replace("occupations = 'smearing', smearing = 'gaussian', degauss = 0.10", "occupations = 'fixed'")
    .replace("    nbnd = 8\n", ""),
}
for name, text in cases.items():
    other = attempt(f"build {name} spiral", lambda text=text: fast._from_text(text))
    if other is None:
        continue
    print("     spiral", other.spiral, "is_meta", other.functional.is_meta)
    d = attempt(f"{name} starting density", other.starting_density)
    if d is None:
        continue
    tau = None
    if other.functional.is_meta:
        tau = attempt("starting tau", lambda: getattr(other, "starting_tau", lambda: None)())
    for label, call in (
            ("run_kpm_dos", lambda: dos.run_kpm_dos(other.system, other.pseudos, d, calculation=other,
                                                    trace="exact", control_variate=False, tau=tau, **kw)),
            ("run_kpm_ldos", lambda: traces.run_kpm_ldos(other.system, other.pseudos, d, [fast.POINT],
                                                         calculation=other, tau=tau, **kw)),
            ("run_kpm_pdos z", lambda: traces.run_kpm_pdos(other.system, other.pseudos, d,
                                                           calculation=other, spin_axis="z", tau=tau, **kw)),
            ("run_kpm_conductivity", lambda: conductivity.run_kpm_conductivity(
                other.system, other.pseudos, d, calculation=other, n_moments=8, n_random=1,
                fermi_energy=0.0, control_variate=False, tau=tau))):
        attempt(f"{name} spiral {label}", call)
jax.clear_caches()

# the result object of the local-axis PDOS on c2
calc, density, h, _ = fast._cell("c2")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    local = traces.run_kpm_pdos(calc.system, calc.pseudos, density, calculation=calc, n_moments=16,
                                fermi_energy=0.0, spin_axis="local", axes=fast.C2_AXES)
    along_z = traces.run_kpm_pdos(calc.system, calc.pseudos, density, calculation=calc, n_moments=16,
                                  fermi_energy=0.0, spin_axis="z")
from defuqumat.projwfc.projections import calculation_channels, spin_columns  # noqa: E402

up, down = spin_columns(calculation_channels(calc))
print("local: mu_0 of v_+- (expect 1):", np.round(local.moments[:, :, 0], 12).tolist())
print("local: sum of the two curves - (z up + z down), moments:",
      float(np.max(np.abs(local.moments.sum(axis=0) - along_z.moments[0, up] - along_z.moments[0, down]))))
print("local: min pdos", float(local.pdos.min()), " charges_at shape", local.charges_at(0.0).shape,
      " select(atom=0) shape", np.shape(local.select(atom=0)), " pdos_by_spin", local.pdos_by_spin.shape)
print("z: nspin", along_z.nspin, "pdos shape", along_z.pdos.shape, " channels s_z",
      [c.s_z for c in along_z.channels])
jax.clear_caches()

# run_kpm_conductivity end to end on si2 at q = 0.25, then the variate against the exact trace
# at one fixed interval (the run's own interval moves with the seed)
import jax.numpy as jnp  # noqa: E402

si, sid, sih, _ = fast._cell("si2")
common = dict(calculation=si, n_moments=8, fermi_energy=-0.2, directions=["z", "x"])
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exact = conductivity.run_kpm_conductivity(si.system, si.pseudos, sid, trace="exact",
                                                  control_variate=False, **common)
        print("run_kpm_conductivity exact: moments", exact.moments.shape, "sigma finite",
              bool(np.all(np.isfinite(exact.sigma))), "sigma shape", np.shape(exact.sigma))
        stoch = conductivity.run_kpm_conductivity(si.system, si.pseudos, sid, n_random=2, seed=1,
                                                  control_variate=True, **common)
        print("run_kpm_conductivity stochastic + variate: sigma finite",
              bool(np.all(np.isfinite(stoch.sigma))))
        centre, half, n = exact.centre, 1.05 * exact.half_width, 8
        dirs = [np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])]
        moving, tangents = conductivity.velocity_tangents(si, (sih,), dirs)
        tangent = tuple(t[0] for t in tangents)
        weights = np.asarray(si.system.kpoints.weights)
        ref = np.asarray(conductivity.conductivity_moments(
            sih, moving[0], tangent, centre, half, jax.random.PRNGKey(0), jnp.asarray(weights), n, 1,
            kind="exact", k_batch=1)[0])
        print("exact two-index moments: max|mu|", float(np.max(np.abs(ref))))
        for variate in (False, True):
            arr = []
            for seed in range(12):
                key = jax.random.fold_in(jax.random.PRNGKey(seed), 0)
                mu = np.asarray(conductivity.conductivity_moments(
                    sih, moving[0], tangent, centre, half, key, jnp.asarray(weights), n, 4,
                    kind="stochastic", k_batch=1)[0])
                if variate:
                    corr, _, _ = conductivity.variate_corrections(
                        si, (sih,), moving, tangents, weights, centre, half, n, 4, seed,
                        -0.2 + 1.4, conductivity.FILTER_DEGREE_SIGMA)
                    mu = mu + np.asarray(corr)[0]
                arr.append(mu)
            arr = np.array(arr)
            mean = arr.mean(axis=0)
            err = arr.real.std(axis=0, ddof=1) / np.sqrt(len(arr))
            z = np.abs(mean.real - ref.real) / np.maximum(err, 1e-300)
            print(f"variate={variate}: max |mean - exact| {np.max(np.abs(mean - ref)):.3e};"
                  f" rms standard error {np.sqrt((err ** 2).mean()):.3e};"
                  f" |Re dev|/stderr: max {z.max():.2f}, rms {np.sqrt((z ** 2).mean()):.2f}"
                  f" over {z.size} entries (unbiased: rms about 1)")
except Exception:  # noqa: BLE001
    traceback.print_exc()
