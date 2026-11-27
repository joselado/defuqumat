"""The per-atom feedback field under spin-orbit coupling: I111's fixed point, per atom.

Usage: harness.py <case> <run> [<run> ...]

  case: 'A<L0>-<L1>' -- 'atomic fsm', both targets along 30 degrees from z in
                the xz plane, lengths L0/10 and L1/10 mu_B (e.g. 'A10-14');
        'D'          -- 'atomic fsm direction', atom 0 at (theta, phi) = (30, 20)
                degrees, atom 1 at (75, 20); the pair is canted and the plane
                of the targets is not a mirror plane of the cubic cell;
        'Dpar'       -- 'atomic fsm direction', both atoms at (30, 20), parallel;
        'D90'        -- 'atomic fsm direction', atom 0 along x and atom 1 along y
                (relax_soc.py's first angle).
  run:  'free'     -- no constraint (STARTING_MOMENTS seeds the density);
        'fsm'      -- the case's scheme, fsm_update = 'elk', FSM_TOLERANCE 1e-5
                      and FSM_ANGLE_TOLERANCE 1e-3 degrees;
        'hold'     -- the last fsm run's per-atom field as a LOCAL_MAGNETIC_FIELDS
                      card, no constraint, started from the last fsm state of
                      the same soc_scale;
        'holdpar'  -- as 'hold' with each atom's field projected on its own
                      target direction (drops the transverse part);
        'holdplane'-- as 'hold' with the component normal to the plane of the two
                      targets dropped ('D' only);
        'holdswap' -- as 'hold' with the two rows swapped;
        'holdzero' -- no field at all from the fsm state;
        'hold0'    -- the soc_scale = 0 fsm run's field held under the current
                      soc_scale, from the soc_scale = 1 fsm state;
        each optionally followed by ':key=value' modifiers: tau=<gain>,
        soc=<soc_scale>, beta=<mixing_beta>, mix=<mixing_mode>,
        it=<max_iterations>, conv=<conv_thr>, a=<celldm(1), bohr> (5.42),
        deg=<degauss, Ry> (0.05), bthr=<becsum_conv_thr> (0: off).

Prints one 'RESULT {json}' line per run. The harness admits the per-atom
schemes under lspinorb itself (the wrapper below), so it reproduces the
measurement at the commit that still refused them.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

import defuqumat
import defuqumat.scf.fields as fields
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf.driver import run_scf
import defuqumat.system.builder as builder
from defuqumat.system.builder import build_system

print("defuqumat from", defuqumat.__file__, flush=True)

_guard = builder._refuse_feedback_spin_orbit


def _measured_guard(constraint, fsm_update):
    if constraint in fields.FEEDBACK_ATOMIC and fsm_update == "elk":
        return
    _guard(constraint, fsm_update)


builder._refuse_feedback_spin_orbit = _measured_guard

PSEUDO = Path(defuqumat.__file__).resolve().parents[1] / "tests" / "data" / "pseudo"

TEMPLATE = """
 &control
    calculation = 'scf'
 /
 &system
    ibrav = 1, celldm(1) = {a}, nat = 2, ntyp = 1,
    ecutwfc = 25.0, ecutrho = 200.0,
    occupations = 'smearing', smearing = 'marzari-vanderbilt', degauss = {deg}
    noncolin = .true.
    nosym = .true.
    noinv = .true.
    lspinorb = .true.
    soc_scale = {soc}
    starting_magnetization(1) = 0.5
{constraint}
 /
 &electrons
    conv_thr = {conv}
    mixing_beta = {beta}
 /
ATOMIC_SPECIES
 Fe 55.847 Fe.rel-pbe-spn-rrkjus_psl.0.2.1.UPF
ATOMIC_POSITIONS (alat)
 Fe 0.00 0.00 0.00
 Fe 0.50 0.50 0.50
STARTING_MOMENTS
{moments}
{local}K_POINTS automatic
 2 2 2 1 1 1
"""


def unit(theta, phi):
    t, p = math.radians(theta), math.radians(phi)
    return np.array([math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)])


def case_of(name):
    """(scheme, targets (2, 3) in mu_B, seed moments (2, 3) in mu_B)."""
    if name.startswith("A"):
        l0, l1 = (int(x) / 10.0 for x in name[1:].split("-"))
        u = unit(30.0, 0.0)
        targets = np.array([l0 * u, l1 * u])
        return "atomic fsm", targets, targets
    if name == "D":
        targets = np.array([unit(30.0, 20.0), unit(75.0, 20.0)])
    elif name == "D90":
        # relax_soc.py's start: atom 0 along x, atom 1 along y, rows of 2 mu_B.
        targets = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        return "atomic fsm direction", targets, targets
    elif name == "Dpar":
        targets = np.array([unit(30.0, 20.0), unit(30.0, 20.0)])
    else:
        raise ValueError(name)
    return "atomic fsm direction", targets, 2.0 * targets


def parse(run):
    head, *mods = run.split(":")
    opts = dict(a=5.42, deg=0.05, bthr=0.0, tau=0.02, soc=1.0, beta=0.05, mix="adaptive", it=1000, conv=1e-10)
    for mod in mods:
        key, value = mod.split("=")
        opts[key] = value if key == "mix" else (int(value) if key == "it" else float(value))
    return head, opts


def _f(value):
    return None if value is None else float(value)


def rows(array):
    return "\n".join(" " + " ".join(f"{float(v):.17e}" for v in row) for row in array)


def held_field(head, case, last, soc):
    """The (2, 3) field a 'hold*' run applies, from the stored fsm results."""
    _, targets, _ = case_of(case)
    units = targets / np.linalg.norm(targets, axis=1, keepdims=True)
    if head == "hold0":
        return np.asarray(last[0.0]["field"])
    field = np.asarray(last[soc]["field"])
    if head == "hold":
        return field
    if head == "holdpar":
        return np.sum(field * units, axis=1, keepdims=True) * units
    if head == "holdplane":
        normal = np.cross(units[0], units[1])
        normal /= np.linalg.norm(normal)
        return field - np.outer(field @ normal, normal)
    if head == "holdswap":
        return field[::-1]
    if head == "holdzero":
        return np.zeros_like(field)
    raise ValueError(head)


def text(case, head, opts, field=None):
    scheme, targets, seed = case_of(case)
    lines = []
    if head == "fsm":
        lines.append(f"    constrained_magnetization = '{scheme}'")
        lines.append(f"    lambda = {opts['tau']}")
        moments = targets
    else:
        moments = seed
    local = ""
    if head.startswith("hold"):
        local = "LOCAL_MAGNETIC_FIELDS\n" + rows(field) + "\n"
    return TEMPLATE.format(a=opts["a"], deg=opts["deg"], soc=opts["soc"], beta=opts["beta"],
                           conv=f"{opts['conv']:.1e}".replace("e", "d"),
                           constraint="\n".join(lines), moments=rows(moments),
                           local=local)


def main():
    case, runs = sys.argv[1], sys.argv[2:]
    scheme, targets, _ = case_of(case)
    units = targets / np.linalg.norm(targets, axis=1, keepdims=True)
    fields.FSM_TOLERANCE = 1.0e-5
    fields.FSM_ANGLE_TOLERANCE = 1.0e-3
    last = {}  # soc_scale -> dict(result=..., field=...)
    for run in runs:
        head, opts = parse(run)
        soc = float(opts["soc"])
        applied = None
        seed = {}
        if head.startswith("hold"):
            needed = (1.0, 0.0) if head == "hold0" else (soc,)
            unconverged = [s for s in needed if s not in last or not last[s]["converged"]]
            if unconverged:
                # A hold of a state that is not self-consistent tests nothing,
                # and its density need not even integrate to the electron count.
                print(f"SKIP {run}: no converged fsm leg at soc_scale {unconverged}", flush=True)
                continue
            applied = held_field(head, case, last, soc)
            source = last[1.0] if head == "hold0" else last[soc]
            seed = dict(starting_from=source["result"])
        system = build_system(parse_pw_input(text(case, head, opts, applied)))
        if applied is not None:
            # The card reached the system row by row: catches a unit, a sign or
            # an order of the atoms that the text could have lost.
            card = np.asarray(system.atomic_b_field, dtype=float)
            assert np.array_equal(card, applied), (card, applied)
        pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
        t0 = time.time()
        if opts["bthr"] > 0.0:
            seed["becsum_conv_thr"] = opts["bthr"]
        result = run_scf(system, pseudos, conv_thr=opts["conv"], max_iterations=opts["it"],
                         mixing_beta=opts["beta"], mixing_mode=opts["mix"], verbose=True, **seed)
        seconds = time.time() - t0
        mf = result.magnetic_field
        field = (np.asarray(mf.atomic, dtype=float)
                 if mf is not None and mf.atomic is not None else np.zeros((2, 3)))
        if head == "fsm":
            last[soc] = dict(result=result, field=field.tolist(),
                             converged=bool(result.converged))
        moments = np.asarray(mf.sphere_moments(result.density, system.cell)
                             if mf is not None and mf.regions is not None
                             else result.site_moments, dtype=float)
        parallel = np.sum(field * units, axis=1)
        perp = field - parallel[:, None] * units
        normal = np.cross(units[0], units[1])
        normal_norm = float(np.linalg.norm(normal))
        out_of_plane = (field @ (normal / normal_norm)).tolist() if normal_norm > 1e-8 else None
        cos = np.clip(np.sum(moments * units, axis=1) / np.linalg.norm(moments, axis=1), -1, 1)
        first = [dict(accuracy=float(h.get("accuracy", float("nan"))),
                      energy=float(h.get("total_energy", float("nan"))),
                      becsum_accuracy=_f(h.get("becsum_accuracy")),
                      site_moments=h.get("site_moments"),
                      site_residuals=(np.asarray(h["site_residuals"]).tolist()
                                      if "site_residuals" in h else None))
                 for h in result.history[:3]]
        out = dict(case=case, run=run, scheme=scheme, converged=bool(result.converged),
                   iterations=int(result.iterations), seconds=seconds,
                   total_energy=repr(float(result.total_energy)),
                   accuracy=float(result.accuracy),
                   field=[[repr(float(v)) for v in row] for row in field],
                   applied=None if applied is None else applied.tolist(),
                   field_parallel=parallel.tolist(),
                   field_perp=perp.tolist(),
                   field_perp_norm=np.linalg.norm(perp, axis=1).tolist(),
                   field_out_of_plane=out_of_plane,
                   moments=moments.tolist(),
                   moment_lengths=np.linalg.norm(moments, axis=1).tolist(),
                   angle_to_target_deg=np.degrees(np.arccos(cos)).tolist(),
                   moment_error=(moments - targets).tolist(),
                   site_moments=np.asarray(result.site_moments, dtype=float).tolist(),
                   first=first,
                   last=[dict(accuracy=float(h.get("accuracy", float("nan"))),
                              energy=repr(float(h.get("total_energy", float("nan")))),
                              becsum_accuracy=_f(h.get("becsum_accuracy")))
                         for h in result.history[-3:]])
        print("RESULT " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
