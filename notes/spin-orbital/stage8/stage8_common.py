"""Shared pieces of the Stage 8 harness: FeO of Stage 1.0, seeds per iron, the
site groups of a seed, and the forces read in the trigonal frame."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE1 = os.path.normpath(os.path.join(HERE, "..", "stage1"))
sys.path.insert(0, STAGE1)

from feo_common import (feo, load_orbitals, unitary_from, save_json,  # noqa: E402,F401
                        trigonal_report)

#: Unit vectors of the trigonal frame: the axis of the magnetic order, the
#: C2'-even direction perpendicular to it in the mirror plane, and the C2' axis.
AXES = {
    "[111]": np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0),
    "[11-2]": np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0),
    "[1-10]": np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0),
}


def seed_per_iron(calc, vectors):
    """Majority full, one minority electron in ``vectors[slot]`` on each iron."""
    from defuqumat.hubbard.occupations import seed_occupations
    setup = calc.calculation.hubbard
    seeds = {atom: (np.ones(5), np.array([1.0, 0, 0, 0, 0])) for atom in setup.atoms}
    ns = np.array(seed_occupations(calc.calculation, seeds))
    for slot in range(setup.nslot):
        u = unitary_from(vectors[slot])
        minority = 1 if np.trace(ns[0, slot]) >= np.trace(ns[1, slot]) else 0
        ns[minority, slot, :5, :5] = u @ ns[minority, slot, :5, :5] @ u.T
    return ns


def allowed_force_space(calc_sym, keys=None):
    """Per atom, the projector on the force directions a group allows.

    ``calc_sym`` is a calculator **with** symmetry; ``keys`` the kept
    operations (``seed_operations``), or ``None`` for the whole group. The
    projector of atom a is the average of the Cartesian rotations of the
    operations that fix a (its site group), so its rank is the number of force
    components the group allows on that atom.
    """
    from defuqumat.system.symmetry import (atom_mapping, cartesian_rotations,
                                           operation_keys, find_operation)
    c = calc_sym.calculation
    group = c.system.symmetry_group(parent=True)
    mapping = np.asarray(atom_mapping(c.system.cell, c.system.structure, group))
    rot = np.asarray(cartesian_rotations(c.system.cell, group))
    all_keys = operation_keys(group)
    chosen = range(group.nsym) if keys is None else [
        s for s in range(group.nsym) if find_operation(keys, all_keys[s]) is not None]
    chosen = list(chosen)
    out = []
    for a in range(c.system.structure.nat):
        site = [s for s in chosen if int(mapping[s, a]) == a]
        out.append(sum(rot[s] for s in site) / len(site))
    return out, len(chosen)


def frame_report(forces):
    """The forces of each atom along the three trigonal axes, Ry/bohr."""
    forces = np.asarray(forces)
    return {name: (forces @ axis).tolist() for name, axis in AXES.items()}
