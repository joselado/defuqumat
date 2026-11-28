"""Third read of 85ff0fa2: the reduced k-set refusal, the lelfield guard, and mutants of the new fast tests.

One process, construction and 8-moment traces only, no SCF and no slow test.
"""
import dataclasses
import inspect
import sys
import textwrap
import time
import traceback
import types
import warnings
from pathlib import Path

import jax
import numpy as np
import pytest

import defuqumat

print("defuqumat:", defuqumat.__file__, flush=True)
ROOT = Path(defuqumat.__file__).resolve().parents[1] / "tests"
sys.path.insert(0, str(ROOT / "unit"))
import test_kpm_spiral as fast  # noqa: E402
from test_spiral_symmetry import ZIGZAG  # noqa: E402

import defuqumat.kpm.bounds as bounds  # noqa: E402
from defuqumat.kpm import conductivity, dos, traces  # noqa: E402
from defuqumat.system.kpoints import KPoints, covers_a_whole_grid, is_reduced  # noqa: E402

T0 = time.time()


def say(*args):
    print(f"[{time.time() - T0:6.0f} s]", *args, flush=True)


def attempt(label, call):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = call()
        say(f"{label}: RAN")
        return out
    except Exception as error:  # noqa: BLE001
        say(f"{label}: [{type(error).__name__}] {str(error)[:230]}")
        return None


def mutate(module, name, old, new):
    """Replace one line of ``module.name`` and rebind it in the module; returns the original."""
    source = textwrap.dedent(inspect.getsource(getattr(module, name)))
    assert source.count(old) == 1, (name, old, source.count(old))
    saved = module.__dict__[name]
    exec(compile(source.replace(old, new), f"<mutant {name}>", "exec"), module.__dict__)
    return saved


def run_test(function, *arguments):
    """The test by hand with ``no_recursion``'s patch; the test-file line where it failed."""
    patch = pytest.MonkeyPatch()

    def forbidden(*args, **kwargs):
        raise AssertionError("a refused call reached the recursion")

    patch.setattr(bounds, "spectral_interval", forbidden)
    patch.setattr(dos, "spectral_interval", forbidden)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            function(*arguments)
        return "PASSED"
    except BaseException as error:  # noqa: BLE001
        lines = [f.lineno for f in traceback.extract_tb(error.__traceback__)
                 if f.filename.endswith("test_kpm_spiral.py")]
        return (f"FAILED at test line {lines[-1] if lines else '?'}: "
                f"{type(error).__name__}: {str(error)[:150]!r}")
    finally:
        patch.undo()


def refuses(patch):
    return fast.test_what_a_spiral_kpm_trace_still_refuses(patch, None)


def lelfield():
    return fast.test_lelfield_and_a_meta_gga_are_refused_on_real_cells(None)


# -- P1: the symmetrised zigzag at 4 Ry, construction only ------------------------------
say("== P1: the symmetrised zigzag (spin space group of 4), kpm_setup(trace='dos')")
zz = fast._from_text(ZIGZAG.replace("ecutwfc = 25.0", "ecutwfc = 4.0"))
own = zz.system.kpoints
say(f"own k-set: nk {own.nk}, reduced flag {own.reduced}, is_reduced {is_reduced(own)}, "
    f"grid {own.grid}, use_symmetry {zz.use_symmetry}, nsym {zz.symmetries.nsym}")
zz_density = zz.starting_density()
attempt("P1a HEAD, kpoints=None (the facade's default)",
        lambda: dos.kpm_setup(zz.system, zz.pseudos, zz_density, calculation=zz, trace="dos"))
attempt("P1b HEAD, kpoints=the run's own wedge",
        lambda: dos.kpm_setup(zz.system, zz.pseudos, zz_density, kpoints=own, calculation=zz,
                              trace="dos"))
whole_zz = KPoints.automatic((3, 3, 4), (0, 0, 0), zz.system.cell)
say(f"whole grid: nk {whole_zz.nk}, is_reduced {is_reduced(whole_zz)}")
attempt("P1c HEAD, kpoints=the whole 3x3x4 grid (the message's advice)",
        lambda: dos.kpm_setup(zz.system, zz.pseudos, zz_density, kpoints=whole_zz,
                              calculation=zz, trace="dos"))
saved = mutate(dos, "kpm_setup", "        if is_reduced(kpoints):", "        if False:")
got = attempt("P1d guard (b) off, kpoints=the run's own wedge (the parent commit's behaviour)",
              lambda: dos.kpm_setup(zz.system, zz.pseudos, zz_density, kpoints=own,
                                    calculation=zz, trace="dos"))
if got is not None:
    fresh = got[0].system.kpoints
    say(f"   fresh calculation: nk {fresh.nk}, max |k - own| "
        f"{float(np.max(np.abs(np.asarray(fresh.coords) - np.asarray(own.coords)))):.1e}, "
        f"max |w - own| {float(np.max(np.abs(np.asarray(fresh.weights) - np.asarray(own.weights)))):.1e}")
dos.__dict__["kpm_setup"] = saved

# -- P2: c2 (nosym), a partial list with equal weights and no grid recorded --------------
say("== P2: c2 (nosym), kpoints= an equal-weight half of the shifted 1x1x4 grid, as a list")
calc, density, h, _ = fast._cell("c2")
cell = calc.system.cell
say(f"c2 own: nk {calc.system.kpoints.nk}, is_reduced {is_reduced(calc.system.kpoints)}, "
    f"berry_field {calc.berry_field!r}")
whole = KPoints.automatic((1, 1, 4), (0, 0, 1), cell)
crystal = np.asarray(whole.crystal(cell))
say(f"whole shifted grid (crystal z): {np.round(crystal[:, 2], 4).tolist()}, is_reduced {is_reduced(whole)}")
keep = np.array([z % 1.0 < 0.5 for z in crystal[:, 2]])
part = KPoints.from_crystal(crystal[keep], np.ones(int(keep.sum())), cell)
say(f"list: crystal z {np.round(crystal[keep][:, 2], 4).tolist()}, weights {np.asarray(part.weights).tolist()}, "
    f"grid {part.grid}, reduced flag {part.reduced}, is_reduced {is_reduced(part)}, "
    f"covers_a_whole_grid {covers_a_whole_grid(part, cell)}")
a = attempt("P2a exact DOS, kpoints=whole shifted grid",
            lambda: fast._exact_dos(calc, density, kpoints=whole))
b = attempt("P2b exact DOS, kpoints=the equal-weight list",
            lambda: fast._exact_dos(calc, density, kpoints=part))
if a is not None and b is not None:
    same = a.centre == b.centre and a.half_width == b.half_width
    scale = a.samples[0, 0, 0] / b.samples[0, 0, 0]
    say(f"   same interval {same} (centres {a.centre:.6f} {b.centre:.6f}, halves {a.half_width:.6f} "
        f"{b.half_width:.6f}); mu_0 whole {a.samples[0, 0, 0]:.4f} list {b.samples[0, 0, 0]:.4f}; "
        f"max |whole - list * (mu_0 ratio)| = {np.max(np.abs(a.samples[0, 0] - scale * b.samples[0, 0])):.3e}")
jax.clear_caches()

# -- P3: the lelfield guard ----------------------------------------------------------------
say("== P3: carries_a_berry_field")
say("no lelfield, c2:", dos.carries_a_berry_field(calc, (h,)))
say("an object with no berry_field:", dos.carries_a_berry_field(types.SimpleNamespace(), ()))
field = fast._from_text(fast._with_field(fast._text(*fast.CELLS["c2"])))
say(f"c2 with the field: efield {field.berry_field.efield}, active {field.berry_field.active}, "
    f"guard {dos.carries_a_berry_field(field, ())}")
zero = types.SimpleNamespace(berry_field=dataclasses.replace(field.berry_field, efield=0.0))
say("the same setup at efield = 0:", dos.carries_a_berry_field(zero, ()))
say("handed the System (its berry_field is a tuple):", dos.carries_a_berry_field(field.system, ()),
    field.system.berry_field)
del field
plain = fast._from_text(fast._with_field(fast._text(*fast.CELLS["h2-plain"])))
say(f"h2-plain with the field: spiral {plain.spiral}, active {plain.berry_field.active}")
plain_density = plain.starting_density()
for trace in ("dos", "pdos", "ldos"):
    attempt(f"P3 not a spiral, lelfield active, kpm_setup(trace={trace!r})",
            lambda trace=trace: dos.kpm_setup(plain.system, plain.pseudos, plain_density,
                                              calculation=plain, trace=trace))
del plain
jax.clear_caches()

# -- mutants of the new fast tests ---------------------------------------------------------
say("== mutants; unmutated first")
say("baseline refuses:", run_test(refuses, pytest.MonkeyPatch()))
say("baseline lelfield/meta:", run_test(lelfield))
MUTANTS = [
    ("b: kpm_setup without the reduced k-set refusal", dos, "kpm_setup",
     "        if is_reduced(kpoints):", "        if False:", "refuses"),
    ("F4: require_a_kpm_regime without the allowlist", dos, "require_a_kpm_regime",
     "        if trace not in SPIRAL_TRACES:", "        if False:", "refuses"),
    ("c1: _kpm_spin_axis without the wavefunctions check", traces, "_kpm_spin_axis",
     '        if getattr(result, "wavefunctions", None) is None:', "        if False:", "refuses"),
    ("c2: _kpm_spin_axis without _unit_axes", traces, "_kpm_spin_axis",
     "            _unit_axes(axes, system.structure.nat)", "            pass", "refuses"),
    ("c3: _kpm_spin_axis without the array-with-axes check", traces, "_kpm_spin_axis",
     '        return "local"\n    if axes is not None:', '        return "local"\n    if False:',
     "refuses"),
    ("a: carries_a_berry_field on h.berry alone", dos, "carries_a_berry_field",
     '    if field is not None and bool(getattr(field, "active", False)):', "    if False:",
     "lelfield"),
    ("a, conductivity only: require_a_velocity on h.berry", conductivity, "require_a_velocity",
     "    if carries_a_berry_field(calculation, hamiltonians):",
     '    if any(getattr(h, "berry", None) is not None for h in hamiltonians):', "lelfield"),
    ("meta: require_a_kpm_regime without the meta-GGA refusal", dos, "require_a_kpm_regime",
     "        if calculation.functional.is_meta:", "        if False:", "lelfield"),
]
for label, module, name, old, new, which in MUTANTS:
    try:
        saved = mutate(module, name, old, new)
    except AssertionError as error:
        say(f"mutant {label}: NOT BUILT {error}")
        continue
    try:
        outcome = (run_test(refuses, pytest.MonkeyPatch()) if which == "refuses"
                   else run_test(lelfield))
    finally:
        module.__dict__[name] = saved
    say(f"mutant {label}: {outcome}")
    jax.clear_caches()

# -- P1e: the own wedge passed explicitly gives the own trace (guard off) -----------------
say("== P1e: zigzag, exact DOS (8 moments) on the own k-set against kpoints=own, guard (b) off")
saved = mutate(dos, "kpm_setup", "        if is_reduced(kpoints):", "        if False:")
try:
    a = attempt("own", lambda: fast._exact_dos(zz, zz_density, n_moments=8))
    b = attempt("kpoints=own", lambda: fast._exact_dos(zz, zz_density, n_moments=8, kpoints=own))
    if a is not None and b is not None:
        say(f"   same interval {a.centre == b.centre and a.half_width == b.half_width}; mu_0 "
            f"{a.samples[0, 0, 0]:.4f}; max |own - passed| {np.max(np.abs(a.samples - b.samples)):.3e}")
finally:
    dos.__dict__["kpm_setup"] = saved
say("done")
