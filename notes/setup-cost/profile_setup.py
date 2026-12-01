"""Where the time to the first SCF iteration goes, on a PAW slab with a U.

Stage 9a of ``plans/spin-orbital-model.md``. The cell is a **stand-in**: a 1T
PtO2-like layer (Pt at the centre, two O above and below) with about 20
angstrom of vacuum, PAW datasets on both species (``Pt.pbe-n-kjpaw_psl.0.1``,
``O.pbe-kjpaw``), ``U Pt-5d 4.0`` on ortho-atomic projectors, collinear
``nspin = 2``, 30/240 Ry, a 6x6x1 mesh. It is chosen for cost (a few atoms,
a long vacuum axis, augmentation on every atom), not for its physics.

One process is one sample: the kernel cache on disk is warm from an earlier
process, while the in-memory caches of JAX are empty, which is what a user
waits for on a second run. The first process of a series is the warm-up and
is not counted.

    python profile_setup.py --sym nosym --out run.json [--profile run.prof]

What is measured:

* the wall time from ``Calculator.from_keywords`` to the first call of
  ``Calculation.diagonalize`` (``setup_s``, what ``pw.x`` calls ``init_run``:
  the starting wavefunctions and the first potential are built inside the first
  iteration here), to the top of the first iteration, and the first three
  iterations (marked by ``next_ethr``, called once at the top of every one);
* inclusive and exclusive wall time of the named setup builders, patched with a
  timer that blocks on the arrays they return;
* every JAX compile event (``jax.monitoring``: tracing, lowering, backend
  compile, cache retrieval) attributed to the innermost named builder that was
  running, or to ``iteration 1`` and so on inside the loop.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

T_PROCESS = time.perf_counter()

parser = argparse.ArgumentParser()
parser.add_argument("--sym", choices=("sym", "nosym"), default="nosym")
parser.add_argument("--kmesh", type=int, default=6)
parser.add_argument("--vacuum", type=float, default=20.0)
parser.add_argument("--iterations", type=int, default=3)
parser.add_argument("--projectors", default="ortho-atomic")
parser.add_argument("--no-u", action="store_true")
parser.add_argument("--sync", action="store_true",
                    help="synchronous CPU dispatch, so a profile charges each op to its caller")
parser.add_argument("--out", default=None)
parser.add_argument("--profile", default=None)
parser.add_argument("--write-pwx", default=None,
                    help="write the pw.x input of the same cell to this path and stop")
parser.add_argument("--energies", default=None,
                    help="write the first iterations' energies and eigenvalues (npz)")
args = parser.parse_args()

import numpy as np  # noqa: E402

import jax  # noqa: E402
import jax.monitoring  # noqa: E402

if args.sync:
    jax.config.update("jax_cpu_enable_async_dispatch", False)

import defuqumat  # noqa: E402
from defuqumat import Calculator  # noqa: E402
from defuqumat.units import RY_TO_EV  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
T_IMPORT = time.perf_counter()

HERE = os.path.dirname(os.path.abspath(__file__))
# The datasets of the checkout whose package is imported, so the same script
# runs against another worktree's code (an A/B) from anywhere.
PSEUDO = os.path.join(os.path.dirname(os.path.dirname(defuqumat.__file__)),
                      "tests", "data", "pseudo")

A = 3.14          # angstrom, in-plane
DZ = 1.00         # angstrom, height of O above Pt
C = 2 * DZ + args.vacuum


def keywords():
    return dict(
        lattice="hexagonal", a=A, c=C,
        atoms=[("Pt", (0.0, 0.0, 0.5)),
               ("O", (1 / 3, 2 / 3, 0.5 + DZ / C)),
               ("O", (2 / 3, 1 / 3, 0.5 - DZ / C))],
        pseudos={"Pt": "Pt.pbe-n-kjpaw_psl.0.1.UPF", "O": "O.pbe-kjpaw.UPF"},
        ecut=30.0 * RY_TO_EV, ecutrho=240.0 * RY_TO_EV,
        kmesh=(args.kmesh, args.kmesh, 1),
        smearing=0.01 * RY_TO_EV, smearing_type="mv", spin="collinear",
        hubbard=None if args.no_u else {"U": {"Pt-5d": 4.0}},
        hubbard_projectors=args.projectors,
        qe={"system": {"nosym": args.sym == "nosym", "starting_magnetization(1)": 0.1},
            "electrons": {"conv_thr": 1e-9, "mixing_beta": 0.3}},
    )


if args.write_pwx:
    from defuqumat.io.keywords import pw_input_text
    text = pw_input_text(**keywords())
    text = text.replace("&control", "&control\n    prefix = 'slab'", 1)
    with open(args.write_pwx, "w") as f:
        f.write(text)
    print(text)
    sys.exit(0)

# ----------------------------------------------------------------------------
# the label stack, the timers and the compile listener
# ----------------------------------------------------------------------------

STACK: list[str] = []
INCL = defaultdict(float)
CHILD = defaultdict(float)
COUNT = defaultdict(int)
PER_CALL = defaultdict(list)
EVENTS = defaultdict(lambda: defaultdict(float))   # label -> event -> seconds
EVENT_N = defaultdict(lambda: defaultdict(int))
CACHE = defaultdict(lambda: defaultdict(int))       # label -> hit/miss -> count


def _label() -> str:
    return STACK[-1] if STACK else "(outside)"


def _on_duration(event, duration, **kwargs):
    EVENTS[_label()][event] += duration
    EVENT_N[_label()][event] += 1


def _on_event(event, **kwargs):
    if "cache" in event:
        CACHE[_label()][event] += 1


jax.monitoring.register_event_duration_secs_listener(_on_duration)
jax.monitoring.register_event_listener(_on_event)


def _block(value):
    try:
        jax.block_until_ready(value)
    except Exception:  # a non-array return, or a tracer
        pass
    return value


def timed(function, label):
    def wrapper(*a, **k):
        STACK.append(label)
        start = time.perf_counter()
        try:
            return _block(function(*a, **k))
        finally:
            elapsed = time.perf_counter() - start
            STACK.pop()
            INCL[label] += elapsed
            COUNT[label] += 1
            PER_CALL[label].append(elapsed)
            if STACK:
                CHILD[STACK[-1]] += elapsed
    wrapper.__wrapped__ = function
    return wrapper


def patch(module, name, label, also=()):
    original = getattr(module, name)
    wrapped = timed(original, label)
    setattr(module, name, wrapped)
    for other in also:
        if getattr(other, name, None) is original:
            setattr(other, name, wrapped)


import defuqumat.scf.driver as driver  # noqa: E402
import defuqumat.system.builder as builder  # noqa: E402
import defuqumat.system.symmetry as symmetry  # noqa: E402
import defuqumat.system.kpoints as kpoints  # noqa: E402
import defuqumat.pseudo.projectors as projectors  # noqa: E402

patch(driver, "build_basis", "G-vectors and FFT (build_basis)")
patch(driver, "_projector_core", "beta radial tables (_projector_core)")
patch(projectors.ProjectorCore, "at_positions", "beta at positions (vkb)")
patch(driver, "build_augmentation", "augmentation Q_ij(G)")
patch(driver, "build_paw", "PAW one-centre setup")
for name in ("species_local_potential", "species_core_charge", "species_atomic_charge",
             "combine_species"):
    if hasattr(driver, name):
        patch(driver, name, "local, core, atomic radial (species_*)")
patch(driver, "build_ewald", "Ewald")
patch(builder, "find_symmetries", "symmetry search", also=(symmetry,))
if hasattr(builder, "irreducible_wedge"):
    patch(builder, "irreducible_wedge", "k-point reduction", also=(kpoints,))
if hasattr(driver, "symmetry_maps"):
    patch(driver, "symmetry_maps", "symmetry maps on the grid")
patch(driver, "build_hubbard_setup", "Hubbard setup (build_hubbard_setup)")
patch(driver.Calculation, "_setup_hubbard", "Hubbard projectors (_setup_hubbard)")
patch(driver.Calculation, "_build_hubbard_projectors", "Hubbard wfcU (orthoUwfc)")
patch(driver.Calculation, "starting_density", "starting density")
patch(driver.Calculation, "starting_ns", "starting ns")
patch(driver.Calculation, "starting_wavefunctions", "starting wavefunctions (wfcinit)")
# The PAW one-centre energy and potential, called once per potential (each iteration).
patch(driver.Calculation, "onecenter", "PAW one-centre terms (onecenter)")

ITER_TOP: list[float] = []
_next_ethr = driver.next_ethr


def _marked(*a, **k):
    ITER_TOP.append(time.perf_counter())
    # Everything after this, until the next top, belongs to this iteration.
    while STACK and STACK[-1].startswith("iteration"):
        STACK.pop()
    STACK.append(f"iteration {len(ITER_TOP)}")
    return _next_ethr(*a, **k)


driver.next_ethr = _marked

# The first diagonalization is where ``pw.x``'s ``init_run`` has ended: its
# ``wfcinit``, ``potinit`` and ``newd`` are all before it, and here the starting
# wavefunctions and the first potential are built inside the first iteration.
FIRST_DIAG: list[float] = []
_diagonalize = driver.Calculation.diagonalize


def _diag_marked(self, *a, **k):
    if not FIRST_DIAG:
        FIRST_DIAG.append(time.perf_counter())
    return _diagonalize(self, *a, **k)


driver.Calculation.diagonalize = _diag_marked

# ----------------------------------------------------------------------------
# the run
# ----------------------------------------------------------------------------

profiler = None
if args.profile:
    import cProfile
    profiler = cProfile.Profile()
    profiler.enable()

T0 = time.perf_counter()
STACK.append("from_keywords (parse, System, k-points)")
calc = Calculator.from_keywords(pseudo_dir=PSEUDO, **keywords())
STACK.pop()
T1 = time.perf_counter()
STACK.append("Calculation (other)")
calculation = calc.calculation
STACK.pop()
T2 = time.perf_counter()
STACK.append("run_scf before the loop (other)")
import warnings  # noqa: E402
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    scf = calc.get_scf(max_iterations=args.iterations)
T3 = time.perf_counter()
STACK.clear()

if profiler is not None:
    profiler.disable()
    profiler.dump_stats(args.profile)

INCL["from_keywords (parse, System, k-points)"] += T1 - T0
INCL["Calculation (other)"] += T2 - T1
INCL["run_scf before the loop (other)"] += (ITER_TOP[0] if ITER_TOP else T3) - T2
for i, top in enumerate(ITER_TOP):
    end = ITER_TOP[i + 1] if i + 1 < len(ITER_TOP) else T3
    INCL[f"iteration {i + 1}"] += end - top

basis = calculation.basis
info = dict(
    sym=args.sym, kmesh=args.kmesh, vacuum=args.vacuum, projectors=args.projectors,
    hubbard=not args.no_u,
    nk=int(calculation.system.kpoints.nk), nsym=int(calculation.symmetries.nsym),
    dense_grid=list(map(int, basis.dense.grid)), smooth_grid=list(map(int, basis.smooth.grid)),
    ngm=int(basis.dense.ngm), npwx=int(basis.npwx),
    threads=os.environ.get("OMP_NUM_THREADS"), affinity=sorted(os.sched_getaffinity(0)),
    import_s=T_IMPORT - T_PROCESS,
    from_keywords_s=T1 - T0, calculation_s=T2 - T1,
    to_first_iteration_s=(ITER_TOP[0] - T0) if ITER_TOP else None,
    setup_s=(FIRST_DIAG[0] - T0) if FIRST_DIAG else None,
    first_iteration_after_setup_s=(
        (ITER_TOP[1] if len(ITER_TOP) > 1 else T3) - FIRST_DIAG[0]) if FIRST_DIAG else None,
    iterations_s=[(ITER_TOP[i + 1] if i + 1 < len(ITER_TOP) else T3) - t
                  for i, t in enumerate(ITER_TOP)],
    total_s=T3 - T0,
    maxrss_mb=__import__("resource").getrusage(
        __import__("resource").RUSAGE_SELF).ru_maxrss / 1024,
    energy=float(scf.total_energy),
)

labels = sorted(INCL, key=lambda l: -INCL[l])
rows = []
for label in labels:
    ev = EVENTS.get(label, {})
    rows.append(dict(
        label=label, calls=COUNT.get(label, 1), inclusive=INCL[label],
        exclusive=INCL[label] - CHILD.get(label, 0.0),
        trace=sum(v for k, v in ev.items() if "trace" in k or "tracing" in k),
        lower=sum(v for k, v in ev.items() if "mlir" in k or "lower" in k),
        backend_compile=sum(v for k, v in ev.items() if "backend_compile" in k),
        cache_retrieval=sum(v for k, v in ev.items() if "cache_retrieval" in k),
        compiles=EVENT_N.get(label, {}).get("/jax/core/compile/backend_compile_duration", 0),
        cache=dict(CACHE.get(label, {})),
        per_call=PER_CALL.get(label, []),
    ))
for label, ev in EVENTS.items():
    if label not in INCL:
        rows.append(dict(label=label, calls=0, inclusive=0.0, exclusive=0.0,
                         events={k: v for k, v in ev.items()}))

info["rows"] = rows
info["event_names"] = sorted({k for ev in EVENTS.values() for k in ev})

print(json.dumps({k: v for k, v in info.items() if k != "rows"}, indent=1))
# ``#exe`` counts the executables requested (``backend_compile_duration`` events,
# which JAX emits on a persistent-cache hit too); ``cache`` in the json says how
# many of them were hits.
print(f"{'stage':48s} {'n':>4s} {'incl':>8s} {'excl':>8s} {'trace':>7s} {'lower':>7s} "
      f"{'compile':>8s} {'cache':>7s} {'#exe':>5s}")
for r in rows:
    if "events" in r:
        continue
    print(f"{r['label'][:48]:48s} {r['calls']:4d} {r['inclusive']:8.3f} {r['exclusive']:8.3f} "
          f"{r['trace']:7.3f} {r['lower']:7.3f} {r['backend_compile']:8.3f} "
          f"{r['cache_retrieval']:7.3f} {r['compiles']:5d}")

if args.energies:
    np.savez(args.energies, energy=scf.total_energy,
             eigenvalues=np.asarray(scf.eigenvalues_by_spin),
             density=np.asarray(scf.density),
             ns=np.asarray(scf.ns) if scf.ns is not None else np.zeros(0))
if args.out:
    with open(args.out, "w") as f:
        json.dump(info, f, indent=1)
