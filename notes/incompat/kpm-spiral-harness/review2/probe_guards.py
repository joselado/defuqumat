"""Second read, probe 1: do the spiral guards fire below the facade and without ``calculation=``?"""
import sys
import traceback
import types
import warnings
from pathlib import Path

import numpy as np

import defuqumat

print("defuqumat:", defuqumat.__file__)
ROOT = Path(defuqumat.__file__).resolve().parents[1] / "tests"
sys.path.insert(0, str(ROOT / "unit"))
import test_kpm_spiral as fast  # noqa: E402

import defuqumat.kpm.bounds as bounds  # noqa: E402
import defuqumat.kpm.dos as kdos  # noqa: E402
from defuqumat.kpm import conductivity, dos, moments, traces  # noqa: E402

REC = {"n": 0}
_real_interval = bounds.spectral_interval


def counted(*a, **k):
    REC["n"] += 1
    return _real_interval(*a, **k)


bounds.spectral_interval = counted
kdos.spectral_interval = counted


def attempt(name, call):
    before = REC["n"]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = call()
        print(f"[RAN ] {name}: returned {type(out).__name__}"
              f" (recursions {REC['n'] - before})", flush=True)
        return out
    except Exception as error:  # noqa: BLE001
        text = str(error).replace("\n", " ")[:230]
        print(f"[{type(error).__name__}] {name}: {text}"
              f" (recursions before refusal {REC['n'] - before})", flush=True)
        return None


calc, density, h, _ = fast._cell("c2")
S, P = calc.system, calc.pseudos
kw = dict(n_moments=8, fermi_energy=0.0)

# 1. no calculation=: the door reads system.spiral
r = attempt("pdos, no calculation, default axis", lambda: traces.run_kpm_pdos(S, P, density, **kw))
r = attempt("pdos z, no calculation", lambda: traces.run_kpm_pdos(S, P, density, spin_axis="z", **kw))
if r is not None:
    print("     nspin", r.nspin, "spin_axis", r.spin_axis)
r = attempt("pdos transverse axis, no calculation",
            lambda: traces.run_kpm_pdos(S, P, density, spin_axis=[1.0, 0, 0], **kw))
attempt("dos spin_resolved, no calculation",
        lambda: dos.run_kpm_dos(S, P, density, spin_resolved=True, n_random=1,
                                control_variate=False, **kw))
attempt("unfolded, no calculation",
        lambda: traces.run_kpm_unfolded(S, P, density, np.asarray(S.cell.at), [(0.0, 0.0, 0.0)], **kw))
# 3. the allowlist arm
attempt("kpm_setup trace=unfolded",
        lambda: dos.kpm_setup(S, P, density, calculation=calc, trace="unfolded"))
# 6. a result without states
none_result = types.SimpleNamespace(wavefunctions=None, occupations=None)
attempt("pdos local, result without wavefunctions",
        lambda: traces.run_kpm_pdos(S, P, density, calculation=calc, result=none_result, **kw))
# axes of the wrong shape, zero axis
attempt("pdos local, axes zero",
        lambda: traces.run_kpm_pdos(S, P, density, calculation=calc, axes=[0.0, 0, 0], **kw))
# spin_axis='z' with result (ignored?) and axes transverse
attempt("pdos z with transverse axes",
        lambda: traces.run_kpm_pdos(S, P, density, calculation=calc, spin_axis="z",
                                    axes=[1.0, 0, 0], **kw))
# vector -z
r = attempt("pdos vector -z", lambda: traces.run_kpm_pdos(S, P, density, calculation=calc,
                                                           spin_axis=[0, 0, -1.0], **kw))
rz = attempt("pdos z", lambda: traces.run_kpm_pdos(S, P, density, calculation=calc,
                                                    spin_axis="z", **kw))
if r is not None and rz is not None:
    from defuqumat.projwfc.projections import calculation_channels, spin_columns
    up, down = spin_columns(calculation_channels(calc))
    print("     -z row0 is down:", float(np.max(np.abs(r.moments[0] - rz.moments[0, down]))),
          " row1 is up:", float(np.max(np.abs(r.moments[1] - rz.moments[0, up]))))
# spin_axis vector together with axes= (which wins?)
r2 = attempt("pdos vector +z with axes=C2_AXES (which wins)",
             lambda: traces.run_kpm_pdos(S, P, density, calculation=calc, spin_axis=[0, 0, 1.0],
                                         axes=fast.C2_AXES, **kw))
if r2 is not None:
    print("     label", r2.spin_axis, "axes", np.round(r2.spin_axes, 3).tolist())
# local with both axes and result: axes win silently?
# a spiral PDOS through spin_axis='local' with a per-atom axes containing transverse parts is allowed (by design)

# direct lower entries on a spiral: point_vectors with the nk-row k-list, velocity on nk rows
attempt("point_vectors with nk rows",
        lambda: traces.point_vectors(h, np.asarray(S.kpoints.crystal(S.cell)), [fast.POINT],
                                     float(S.cell.volume)))
attempt("at_kcart nk rows", lambda: calc.at_kcart(S.kpoints.cartesian(S.cell)))

# 5. the ultrasoft spiral: LDOS and conductivity
try:
    us, usd, ush, _ = fast._cell("o2-us")
    attempt("US spiral ldos", lambda: traces.run_kpm_ldos(us.system, us.pseudos, usd, [fast.POINT],
                                                          calculation=us, **kw))
    attempt("US spiral conductivity", lambda: conductivity.run_kpm_conductivity(
        us.system, us.pseudos, usd, calculation=us, n_moments=8, n_random=1, fermi_energy=0.0,
        control_variate=False))
    attempt("US spiral kpm_moments direct (unwrapped)",
            lambda: dos.kpm_moments((ush,), np.asarray(us.system.kpoints.weights), 0.0, 50.0, 8,
                                    trace="exact"))

    def wrapped():
        from defuqumat.kpm.overlap import symmetrized
        return dos.kpm_moments(symmetrized((ush,), k_batch=1), np.asarray(us.system.kpoints.weights),
                               0.0, 50.0, 8, trace="exact")
    attempt("US spiral symmetrized() then kpm_moments", wrapped)
    attempt("US spiral velocity_tangents direct",
            lambda: conductivity.velocity_tangents(us, (ush,), [np.array([0.0, 0.0, 1.0])]))
    attempt("US spiral chebyshev_moments direct (given)", lambda: traces._given_moments(
        (ush,), np.zeros((us.system.kpoints.nk, 1, ush.ndim), complex), 0.0, 50.0, 8,
        np.asarray(us.system.kpoints.weights), 1))
except Exception:  # noqa: BLE001
    traceback.print_exc()

# 4. a real meta-GGA spiral and a real lelfield spiral
c2 = fast._text(*fast.CELLS["c2"])
for name, text in (
        ("tb09", c2.replace("noncolin = .true.", "noncolin = .true.\n    input_dft = 'tb09'")),
        ("lelfield", c2.replace("calculation = 'scf'",
                                "calculation = 'scf'\n    lelfield = .true.\n    efield_cart(3) = 0.001")
         .replace("occupations = 'smearing', smearing = 'gaussian', degauss = 0.10", "nbnd = 2")
         .replace("    nbnd = 8\n", ""))):
    def build(text=text):
        return fast._from_text(text)
    other = attempt(f"build {name} spiral", build)
    if other is None:
        continue
    d = other.starting_density()
    attempt(f"{name} spiral run_kpm_dos", lambda: dos.run_kpm_dos(
        other.system, other.pseudos, d, calculation=other, trace="exact", control_variate=False,
        **kw))
    attempt(f"{name} spiral run_kpm_ldos", lambda: traces.run_kpm_ldos(
        other.system, other.pseudos, d, [fast.POINT], calculation=other, **kw))

# conductivity on the DFT+U spiral below the door
hu, hud, huh, huns = fast._cell("h2-u")
attempt("DFT+U spiral velocity_tangents direct",
        lambda: conductivity.velocity_tangents(hu, (huh,), [np.array([0.0, 0.0, 1.0])], ns=huns))
attempt("DFT+U spiral pdos z", lambda: traces.run_kpm_pdos(hu.system, hu.pseudos, hud, calculation=hu,
                                                           ns=huns, spin_axis="z", **kw))
attempt("DFT+U spiral pdos z without ns", lambda: traces.run_kpm_pdos(
    hu.system, hu.pseudos, hud, calculation=hu, spin_axis="z", **kw))

# host-only check of the frame turn: q . tau = 1/8 -> the turned axis is the lab one turned by +45 deg
from defuqumat.workflows.pdos import laboratory_to_turned, turned_to_laboratory  # noqa: E402

fake = types.SimpleNamespace(spiral=True, system=types.SimpleNamespace(
    spiral_q=np.array([0.0, 0.0, 0.25]),
    cell=None,
    structure=types.SimpleNamespace(positions_crystal=lambda cell: np.array([[0.0, 0.0, 0.5],
                                                                              [0.3, 0.1, 1.5]]))))
lab = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.3]])
turned = laboratory_to_turned(lab, fake)
print("lab x at q.tau=1/8 -> turned", np.round(turned[0], 6), "(expect +45 deg: 0.7071, 0.7071, 0)")
print("lab (0,1,.3) at q.tau=3/8 -> turned", np.round(turned[1], 6), "(expect y turned by +135 deg: -0.7071,-0.7071,0.3)")
print("round trip", float(np.max(np.abs(turned_to_laboratory(turned, fake) - lab))))
