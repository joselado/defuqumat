"""Check 2 and 3: where the factor is drawn, the gamma-only start, and single precision."""
import sys
import tempfile
import warnings

WT = "/u/40/ladovj1/data/Documents/programs/claude/defuqumat/.claude/worktrees/agent-a335000157a56bda4"
sys.path.insert(0, WT)
sys.path.insert(0, WT + "/tests/unit")

import numpy as np  # noqa: E402

import defuqumat  # noqa: E402
from defuqumat.calculator import Calculator  # noqa: E402
from defuqumat.scf import driver  # noqa: E402
from defuqumat.scf.driver import Calculation, run_scf  # noqa: E402
from test_gamma_davidson_real import GAMMA, COMPLEX_ROUTE_ENERGY  # noqa: E402

print(f"defuqumat from {defuqumat.__file__}", flush=True)
warnings.simplefilter("ignore")
PSEUDO = WT + "/tests/data/pseudo"

# --- a recorder on the factor and on the start ------------------------------
log = []
real_factor = driver.atomic_random_factor
real_start = Calculation.starting_wavefunctions


def factor(*args, **kwargs):
    log.append(("factor", args[:4]))
    return real_factor(*args, **kwargs)


def start(self, hamiltonians, nbnd, span=None, rows=None, startingwfc="atomic+random"):
    log.append(("start", span is None, startingwfc, nbnd))
    return real_start(self, hamiltonians, nbnd, span=span, rows=rows, startingwfc=startingwfc)


driver.atomic_random_factor = factor
Calculation.starting_wavefunctions = start


def take():
    out = list(log)
    log.clear()
    return out


SI = (WT + "/tests/data/qe/si-scf-nosym.in")
SI_TEXT = """
 &control
    calculation = 'scf'
 /
 &system
    ibrav = 2, celldm(1) = 10.2, nat = 2, ntyp = 1, ecutwfc = 12.0
 /
 &electrons
    conv_thr = 1.0d-10
 /
ATOMIC_SPECIES
 Si 28.086 Si.pz-vbc.UPF
ATOMIC_POSITIONS crystal
 Si 0.00 0.00 0.00
 Si 0.26 0.25 0.24
K_POINTS (automatic)
 2 2 2 0 0 0
"""
calc = Calculator.from_text(SI_TEXT, PSEUDO, announce=False)
fresh = calc.get_scf()
print("fresh default:", take(), fresh.iterations, flush=True)
calc.get_scf(startingwfc="atomic")
print("fresh atomic:", take(), flush=True)
calc.get_scf(nbnd=10)
print("nbnd 10 > natomwfc 8:", take(), flush=True)
run_scf(calc.system, calc.pseudos, starting_from=fresh, conv_thr=1e-10)
print("starting_from=result:", take(), flush=True)
with tempfile.TemporaryDirectory() as tmp:
    run_scf(calc.system, calc.pseudos, max_iterations=2, conv_thr=1e-10,
            checkpoint_dir=tmp, checkpoint_every=1)
    print("checkpointed first leg:", take(), flush=True)
    resumed = run_scf(calc.system, calc.pseudos, conv_thr=1e-10,
                      checkpoint_dir=tmp, checkpoint_every=1)
    print("checkpoint resume:", take(), resumed.iterations, flush=True)
relax = calc.get_relax(nstep=3)
print("relax steps:", len(relax.steps), take(), flush=True)
Calculator.from_text(SI_TEXT, PSEUDO, announce=False, startingwfc="atomic").get_relax(nstep=2)
print("relax with a calculator default 'atomic':", take(), flush=True)

# --- gamma-only storage -----------------------------------------------------
gcalc = Calculator.from_text(GAMMA, PSEUDO, announce=False)
gc = gcalc.calculation
print("gamma_only in force:", gc.basis.planewaves.gamma_only, "npwx", gc.basis.npwx, flush=True)
hams = gc.hamiltonian(gc.potential(gc.starting_density()).v_scf)
starts = {s: np.asarray(gc.starting_wavefunctions(hams, 4, startingwfc=s))
          for s in ("atomic+random", "atomic")}
take()
print("gamma starts differ by", np.abs(starts["atomic+random"] - starts["atomic"]).max(), flush=True)
for s, w in starts.items():
    print(f"gamma {s}: max |Im c(0)| of the start {np.abs(w[..., 0].imag).max():.3e}, "
          f"min |Re c(0)| {np.abs(w[..., 0].real).min():.3e}", flush=True)
rot = driver._rotate_all
driver._rotate_all = lambda h, v, nbnd, kb, indices=None: (None, v[..., :nbnd, :])
pre = np.asarray(gc.starting_wavefunctions(hams, 4, startingwfc="atomic+random"))
driver._rotate_all = rot
take()
print(f"gamma pre-rotation span: max |Im c(0)| {np.abs(pre[..., 0].imag).max():.3e} "
      "(the factor's phase, removed by rayleigh_ritz)", flush=True)
for s in ("atomic+random", "atomic"):
    r = Calculator.from_text(GAMMA, PSEUDO, announce=False).get_scf(startingwfc=s)
    w = np.asarray(r.wavefunctions)
    print(f"gamma SCF {s}: E={float(r.total_energy)!r} it={r.iterations} "
          f"diff from complex route {float(r.total_energy) - COMPLEX_ROUTE_ENERGY:.2e}, "
          f"final max |Im c(0)| {np.abs(w[..., 0].imag).max():.3e}", flush=True)
take()

# --- single precision on the band side --------------------------------------
f32 = driver.atomic_random_factor(3, 2, 5, 7, np.complex64)
print("factor dtype at complex64:", f32.dtype, flush=True)
sc = Calculation(calc.system, calc.pseudos, band_precision="single")
hams = sc.hamiltonian(sc.potential(sc.starting_density()).v_scf)
w = sc.starting_wavefunctions(hams, 4)
print("single band precision start dtype:", w.dtype, take(), flush=True)
for s in ("atomic+random", "atomic"):
    r = run_scf(calc.system, calc.pseudos, conv_thr=1e-7, band_precision="single",
                startingwfc=s)
    print(f"single {s}: E={float(r.total_energy)!r} it={r.iterations} conv={r.converged}",
          flush=True)
d = run_scf(calc.system, calc.pseudos, conv_thr=1e-7)
print(f"double default: E={float(d.total_energy)!r} it={d.iterations}", flush=True)
