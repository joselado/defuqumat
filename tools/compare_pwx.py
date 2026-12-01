"""Compare a defuqumat ground state with ``pw.x``'s, point by point.

The question this answers is not "do the two codes agree" but "how far apart are
they, at which k-points, and is that distance more than the two convergences
allow". Each piece below is here because a comparison without it once read a
choice as a defect, or a stall as agreement (``notes/incompat/xxxiii3.md``):

* ``pw.x``'s numbers come from its XML, ``<prefix>.save/data-file-schema.xml``,
  which holds the eigenvalues, the totals and the magnetization at full
  precision. The text output prints four decimals in eV, a rounding of 5e-5 eV
  that hides every gap of interest here; it is read only for the per-iteration
  "estimated scf accuracy", which the XML does not keep.
* The two codes reduce the k grid each with its own symmetry search, so the two
  wedges can hold different members of the same star. Points are matched by
  equal Cartesian coordinates, never by index. A point only ``pw.x`` holds is
  folded onto this code's wedge by an operation of the crystal (``pw.x``'s own
  list, with k -> -k where the operation carries time reversal), and the fold is
  checked by its eigenvalues rather than trusted.
* An SCF that sits on a floor above its ``conv_thr`` (the Kubler form on hcp Co
  stalls between 7e-11 and 5e-10 Ry in both codes) agrees with the other code
  only to that floor. So each code's accuracy history is read and called
  ``converged``, ``floor`` or ``not converged``, and the eigenvalue gap is put
  against ``sqrt(accuracy)``, the scale of a first-order error in the density.

Everything below ``# --- running`` imports defuqumat or starts a process; the
rest is numpy and the standard library, so reading and comparing saved files
takes a fraction of a second.

Library::

    from compare_pwx import read_pwx, load_state, compare
    ref = read_pwx("runs/ni-tight.save", text_output="runs/ni-tight.out")
    ours = load_state("runs/ni-tight-kubler-ours.npz", conv_thr=1e-13)
    print(compare(ref, ours, bands=22).table())

    ours = run_ours(text, overrides={"noncollinear_gga": "kubler"}, pseudo_dir=...)
    save_state(ours, "ni-kubler.npz")

Command line::

    python3 tools/compare_pwx.py compare runs/ni-tight.save --pwx-out runs/ni-tight.out \\
        --ours runs/ni-tight-kubler-ours.npz --ours-conv-thr 1e-13 --bands 22
    python3 tools/compare_pwx.py run-ours ni.in --set noncollinear_gga=kubler --save ni-kubler.npz
    python3 tools/compare_pwx.py run-pwx ni.in --workdir runs --prefix ni --pwx path/to/pw.x

``--set`` changes the text this code runs and nothing else (``pw.x`` does not know
``noncollinear_gga``); ``--both`` changes the text of both codes (an LDA arm,
``input_dft=pz``), and must then be given to ``run-pwx`` as well.

This is the accuracy tool; ``tools/compare_qe.py`` is the timing one.
"""

from __future__ import annotations

import os as _os  # noqa: E402
# A measurement or a replay must never resume a state an earlier run left in
# ./defuqumat-checkpoints (plans/memory-management.md, step 3b).
_os.environ["DEFUQUMAT_AUTO_CHECKPOINT"] = "off"
import argparse
import gzip
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: CODATA 2018, as ``defuqumat.units`` builds it (imported there would pull JAX in).
RY_TO_EV = 4.3597447222071e-18 / 1.602176634e-19 / 2.0
#: Two k-points are "the same" below this distance, in 2 pi / alat.
K_TOL = 1e-6
#: QE converges a band to ``ethr`` only where ``wg / wk >= 0.01`` (``sum_band.f90``,
#: ``btype``); an emptier one stops at ``max(5 ethr, 1e-5)`` Ry (``cegterg.f90``).
OCCUPIED = 0.01


# --------------------------------------------------------------------------- states

@dataclass
class Operation:
    """A point operation, acting on Cartesian k in 2 pi / alat."""
    name: str
    rotation: np.ndarray
    time_reversal: bool
    #: ``True`` for a ``crystal_symmetry`` of ``pw.x``'s list, ``False`` for an
    #: operation of the lattice alone (``lattice_symmetry``).
    crystal: bool


@dataclass
class ScfStatus:
    """What one code's SCF delivered. Energies in Ry."""
    conv_thr: float | None = None
    converged: bool | None = None
    iterations: int | None = None
    #: The estimated scf accuracy at every iteration of the last SCF, in Ry; empty
    #: when it was not recorded.
    accuracy: list = field(default_factory=list)
    #: The last one, kept apart because a state can carry it without the history.
    last_accuracy: float | None = None


@dataclass
class State:
    """One code's ground state, in the units of ``pw.x``'s XML converted to Ry."""
    code: str
    source: str
    #: ``(nk, 3)``, Cartesian, 2 pi / alat.
    k: np.ndarray
    #: ``(nk,)``, normalised to sum to 1.
    weights: np.ndarray
    #: ``(nchannel, nk, nbnd)`` in Ry: one channel unless LSDA.
    eigenvalues: np.ndarray
    energy: float
    status: ScfStatus
    #: ``(3,)`` noncollinear, ``(1,)`` collinear, ``None`` unpolarised; mu_B per cell.
    magnetization: np.ndarray | None = None
    absolute_magnetization: float | None = None
    #: ``(nchannel, nk, nbnd)`` as ``wg / wk``, ``pw.x`` only.
    occupations: np.ndarray | None = None
    #: Rows are b1, b2, b3 in 2 pi / alat; ``pw.x`` only.
    reciprocal: np.ndarray | None = None
    symmetries: list = field(default_factory=list)
    #: ``False`` when only the operations flagged with time reversal send k to -k
    #: (a noncollinear magnet); ``True`` when k -> -k holds by itself.
    time_reversal: bool = True


def _open(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else open(path)


def _floats(text: str) -> np.ndarray:
    return np.array([float(x) for x in text.split()])


def _schema(path) -> Path:
    path = Path(path)
    if path.is_dir():
        for name in ("data-file-schema.xml", "data-file-schema.xml.gz"):
            if (path / name).exists():
                return path / name
        raise FileNotFoundError(f"no data-file-schema.xml in {path}")
    return path


def _rotation(matrix: np.ndarray, reciprocal: np.ndarray) -> np.ndarray:
    """The Cartesian action on k of one ``<rotation>`` of ``pw.x``'s XML.

    The XML holds ``s(:,:,isym)`` column by column (``qexsd_init_symmetries``),
    so the printed rows are the columns of ``s``, and ``s`` acts on the crystal
    coordinates of k in the reciprocal basis (``kpoint_grid.f90``). Of the two
    readings, the one that gives an orthogonal Cartesian matrix is taken, so a
    misreading of the layout cannot pass silently.
    """
    basis = reciprocal.T  # columns b_i: k_cart = basis @ c
    inverse = np.linalg.inv(basis)
    for s in (matrix.T, matrix):
        r = basis @ s @ inverse
        if np.allclose(r @ r.T, np.eye(3), atol=1e-8):
            return r
    raise ValueError(f"no orthogonal reading of the rotation {matrix.tolist()}")


def read_pwx_text(path) -> dict:
    """The last SCF of a ``pw.x`` text output: accuracies (Ry), convergence, iterations.

    Only the per-iteration "estimated scf accuracy" is read for its value; it is
    printed with two digits, which is enough to tell a floor from a descent.
    """
    with _open(Path(path)) as f:
        text = f.read()
    blocks = re.split(r"Self-consistent Calculation", text)
    last = blocks[-1] if len(blocks) > 1 else text
    accuracy = [float(x.replace("D", "E")) for x in
                re.findall(r"estimated scf accuracy\s+<\s+(\S+)\s+Ry", last)]
    # The converged iteration prints its accuracy twice: under "total energy" and
    # again under the "!" line. Count iterations, not lines.
    iterations = len(re.findall(r"iteration #\s*\d+", last))
    if iterations and len(accuracy) > iterations:
        accuracy = accuracy[:iterations - 1] + [accuracy[-1]]
    done = re.search(r"convergence has been achieved in\s+(\d+)", last)
    converged = True if done else (False if "convergence NOT achieved" in last else None)
    return {"accuracy": accuracy, "converged": converged,
            "iterations": int(done.group(1)) if done else (iterations or None)}


def read_pwx(path, text_output=None) -> State:
    """``pw.x``'s state from ``data-file-schema.xml`` (a ``.save`` directory, the file, or ``.gz``).

    ``text_output`` is the matching ``pw.x`` output, read only for the accuracy
    history; without it the status holds the XML's last accuracy alone.
    """
    path = _schema(path)
    with _open(path) as f:
        root = ET.parse(f).getroot()
    out = root.find("output")
    hartree = 2.0  # the XML is in Hartree atomic units
    bands = out.find("band_structure")
    lsda = bands.find("lsda").text.strip() == "true"
    noncolin = bands.find("noncolin").text.strip() == "true"
    ks = bands.findall("ks_energies")
    k = np.array([_floats(e.find("k_point").text) for e in ks])
    weights = np.array([float(e.find("k_point").get("weight")) for e in ks])
    eig = np.array([_floats(e.find("eigenvalues").text) for e in ks]) * hartree
    occ = np.array([_floats(e.find("occupations").text) for e in ks])
    if lsda:
        nup = int(bands.find("nbnd_up").text)
        eig = np.stack([eig[:, :nup], eig[:, nup:]])
        occ = np.stack([occ[:, :nup], occ[:, nup:]])
    else:
        eig, occ = eig[None], occ[None]
    lattice = out.find("basis_set").find("reciprocal_lattice")
    reciprocal = np.array([_floats(lattice.find(b).text) for b in ("b1", "b2", "b3")])

    mag = out.find("magnetization")
    domag = False
    moment = absolute = None
    if mag is not None:
        flag = mag.find("do_magnetization")
        domag = flag is not None and flag.text.strip() == "true"
        if mag.find("total_vec") is not None:
            moment = _floats(mag.find("total_vec").text)
        elif mag.find("total") is not None and lsda:
            moment = np.array([float(mag.find("total").text)])
        if mag.find("absolute") is not None and (lsda or noncolin):
            absolute = float(mag.find("absolute").text)

    ops = []
    for sym in out.find("symmetries").findall("symmetry"):
        info = sym.find("info")
        matrix = _floats(sym.find("rotation").text).reshape(3, 3)
        ops.append(Operation(name=info.get("name", "").strip(),
                             rotation=_rotation(matrix, reciprocal),
                             time_reversal=info.get("time_reversal", "false") == "true",
                             crystal=info.text.strip() == "crystal_symmetry"))

    conv = out.find("convergence_info").find("scf_conv")
    status = ScfStatus(converged=conv.find("convergence_achieved").text.strip() == "true",
                       iterations=int(conv.find("n_scf_steps").text),
                       last_accuracy=float(conv.find("scf_error").text) * hartree)
    thr = root.find("input/electron_control/conv_thr")
    if thr is not None:
        status.conv_thr = float(thr.text) * hartree
    if text_output is not None:
        printed = read_pwx_text(text_output)
        status.accuracy = printed["accuracy"]
        if printed["iterations"] != status.iterations or printed["converged"] != status.converged:
            raise ValueError(f"{text_output} is not the run of {path}: it reads "
                             f"{printed['iterations']} iterations, converged {printed['converged']}, "
                             f"the XML {status.iterations}, {status.converged}")
    return State(code="pw.x", source=str(path), k=k, weights=weights / weights.sum(),
                 eigenvalues=eig, energy=float(out.find("total_energy").find("etot").text) * hartree,
                 status=status, magnetization=moment, absolute_magnetization=absolute,
                 occupations=occ, reciprocal=reciprocal, symmetries=ops,
                 time_reversal=not (noncolin and domag))


def save_state(state: State, path) -> Path:
    """This tool's own ``.npz``: everything :func:`load_state` reads back, the history included."""
    s = state.status
    np.savez(path, format="compare_pwx-1", code=state.code, source=state.source, k=state.k,
             weights=state.weights, eigenvalues=state.eigenvalues, energy=state.energy,
             magnetization=np.array([]) if state.magnetization is None else state.magnetization,
             absolute_magnetization=np.nan if state.absolute_magnetization is None
             else state.absolute_magnetization,
             conv_thr=np.nan if s.conv_thr is None else s.conv_thr,
             converged=-1 if s.converged is None else int(s.converged),
             iterations=-1 if s.iterations is None else s.iterations,
             accuracy=np.asarray(s.accuracy, dtype=float),
             last_accuracy=np.nan if s.last_accuracy is None else s.last_accuracy)
    return Path(path)


def load_state(path, conv_thr=None) -> State:
    """A defuqumat state from :func:`save_state`'s ``.npz``, or from the older harness one.

    The harness of ``notes/incompat/xxxiii3-harness/harness.py`` saved ``eig``,
    ``k``, ``w``, ``energy``, ``mvec``, ``absm``, ``iterations`` and ``accuracy``,
    with no history, no ``converged`` and no ``conv_thr``. Pass ``conv_thr`` (from
    the input text) and convergence is read as ``accuracy < conv_thr``.
    """
    d = np.load(path)

    def maybe(key):
        value = float(d[key])
        return None if np.isnan(value) else value

    if "format" in d:
        status = ScfStatus(conv_thr=maybe("conv_thr"),
                           converged=None if int(d["converged"]) < 0 else bool(d["converged"]),
                           iterations=None if int(d["iterations"]) < 0 else int(d["iterations"]),
                           accuracy=[float(x) for x in d["accuracy"]],
                           last_accuracy=maybe("last_accuracy"))
        moment = d["magnetization"] if d["magnetization"].size else None
        eig, k, w, energy = d["eigenvalues"], d["k"], d["weights"], float(d["energy"])
        absolute = maybe("absolute_magnetization")
    else:
        status = ScfStatus(iterations=int(d["iterations"]), last_accuracy=float(d["accuracy"]))
        eig = d["eig"]
        eig = eig[None] if eig.ndim == 2 else eig
        k, w, energy = d["k"], d["w"], float(d["energy"])
        moment = np.atleast_1d(d["mvec"]) if "mvec" in d else None
        absolute = float(d["absm"]) if "absm" in d else None
    if conv_thr is not None:
        status.conv_thr = conv_thr
    if status.converged is None and status.conv_thr is not None and status.last_accuracy is not None:
        status.converged = status.last_accuracy < status.conv_thr
    return State(code="defuqumat", source=str(path), k=np.asarray(k, float),
                 weights=np.asarray(w, float) / np.sum(w), eigenvalues=np.asarray(eig, float),
                 energy=energy, status=status, magnetization=moment,
                 absolute_magnetization=absolute)


# --------------------------------------------------------------------------- floors

@dataclass
class Floor:
    """What a code's ``conv_thr`` delivered: a verdict on its accuracy history."""
    kind: str  # 'converged', 'converged on a floor', 'floor', 'not converged', 'unknown'
    text: str
    #: The accuracy the state carries, in Ry: the last iteration's, floor or not.
    accuracy: float | None = None
    start: int | None = None  # 1-based iteration where a floor begins
    low: float | None = None
    high: float | None = None


def _stall(acc: np.ndarray, min_length: int):
    """The first iteration from which the accuracy neither drops a decade below itself
    nor keeps descending: the fitted slope of ``log10(accuracy)`` over the tail is
    above -0.05, less than a decade in twenty iterations. A slow but steady descent
    (0.7 per iteration, -0.15) is not a floor.
    """
    n = len(acc)
    for j in range(n - min_length + 1):
        tail = acc[j:]
        slope = np.polyfit(np.arange(len(tail)), np.log10(tail), 1)[0]
        if tail.min() > 0.1 * acc[j] and slope > -0.05:
            return j
    return None


def scf_floor(status: ScfStatus, min_length: int = 5) -> Floor:
    """Converged, converged off a floor, stalled on a floor, or still descending.

    A floor is a tail of at least ``min_length`` iterations that never drops a
    decade below where it started and shows no net descent (:func:`_stall`).
    Unconverged with such a tail above ``conv_thr`` is a ``floor``; converged
    after such a tail, within a decade of ``conv_thr``, is ``converged on a
    floor``, meaning that ``conv_thr`` was met by the floor's bounce rather than
    by a descent. That needs the history: a state saved without it reads
    ``converged`` or ``not converged`` and says the history was not recorded.
    """
    acc = np.asarray(status.accuracy, dtype=float)
    thr, last = status.conv_thr, status.last_accuracy
    if last is None and acc.size:
        last = float(acc[-1])
    if acc.size == 0:
        if status.converged is None:
            return Floor("unknown", "no history and no convergence flag", last)
        word = "converged" if status.converged else "not converged"
        return Floor(word if status.converged else "not converged",
                     f"{word} in {status.iterations}, last accuracy {_e(last)} Ry; history not recorded",
                     last)
    if status.converged:
        j = _stall(acc[:-1], min_length) if acc.size > min_length else None
        if j is not None and thr is not None and acc[j:-1].min() < 10 * thr:
            lo, hi = float(acc[j:-1].min()), float(acc[j:-1].max())
            return Floor("converged on a floor",
                         f"converged in {status.iterations}, after {acc.size - 1 - j} iterations between "
                         f"{_e(lo)} and {_e(hi)} Ry from iteration {j + 1}: conv_thr {_e(thr)} sits on a floor",
                         last, j + 1, lo, hi)
        return Floor("converged", f"converged in {status.iterations}, last accuracy {_e(last)} Ry", last)
    j = _stall(acc, min_length)
    if j is not None and (thr is None or acc[j:].min() > thr):
        lo, hi = float(acc[j:].min()), float(acc[j:].max())
        return Floor("floor", f"FLOOR: not converged in {status.iterations}; between {_e(lo)} and "
                     f"{_e(hi)} Ry from iteration {j + 1} on, against conv_thr {_e(thr)}",
                     last, j + 1, lo, hi)
    return Floor("not converged", f"not converged in {status.iterations}, still descending, "
                 f"last accuracy {_e(last)} Ry", last)


# --------------------------------------------------------------------------- matching

@dataclass
class Fold:
    ref: int          # index in pw.x's list
    ours: int         # index in this code's list
    operation: str
    sign: int         # -1 when k is also sent to -k
    kind: str         # 'k+G', 'crystal', 'lattice'
    gap: float        # max |d eps| at this pair, eV, over the compared bands
    runner_up: float | None = None  # the next-best image's gap, for a lattice fold


def _crystal(k: np.ndarray, reciprocal: np.ndarray) -> np.ndarray:
    return np.asarray(k) @ np.linalg.inv(reciprocal)


def match_kpoints(ref: State, ours: State, tol: float = K_TOL):
    """``(pairs, ref_only, ours_only)``: indices matched by equal Cartesian coordinates."""
    pairs, used = [], set()
    for i, kp in enumerate(ref.k):
        d = np.linalg.norm(ours.k - kp, axis=1)
        j = int(np.argmin(d))
        if d[j] < tol and j not in used:
            pairs.append((i, j))
            used.add(j)
    ref_only = [i for i in range(len(ref.k)) if i not in {p[0] for p in pairs}]
    ours_only = [j for j in range(len(ours.k)) if j not in used]
    return pairs, ref_only, ours_only


def _gap(ref: State, ours: State, i: int, j: int, nb: int) -> float:
    return float(np.abs(ours.eigenvalues[:, j, :nb] - ref.eigenvalues[:, i, :nb]).max() * RY_TO_EV)


def fold_points(ref: State, ours: State, ref_only, nb: int, tol: float = K_TOL) -> list:
    """Fold each point only ``pw.x`` holds onto this code's wedge, and measure the fold.

    The candidates are ``pw.x``'s crystal operations, ``k -> s R k`` with ``s = -1``
    where the operation carries time reversal (and either sign when time reversal
    alone is a symmetry). A crystal operation that reaches the wedge is a
    prediction, and its eigenvalue gap is the check. Only when none reaches it are
    the lattice's other operations tried with both signs, the best image kept by
    its eigenvalues and the runner-up's gap printed beside it, since such a fold
    is a selection rather than a prediction.
    """
    if ref.reciprocal is None:
        raise ValueError("folding needs the reciprocal lattice, which pw.x's XML carries")
    ours_c = _crystal(ours.k, ref.reciprocal)

    def images(ops, both):
        found = {}
        for op in ops:
            signs = (1, -1) if both else ((-1,) if op.time_reversal else (1,))
            for s in signs:
                d = ours_c - _crystal(s * (op.rotation @ ref.k[i]), ref.reciprocal)
                hit = np.flatnonzero(np.abs(d - np.round(d)).max(axis=1) < tol)
                for j in hit:
                    # Prefer an image reached without k -> -k: with inversion in
                    # the group the two are the same point, and only a fold that
                    # has no unitary route really needs the reversal.
                    if int(j) not in found or (found[int(j)][1] == -1 and s == 1):
                        found[int(j)] = (op, s)
        return found

    folds = []
    for i in ref_only:
        crystal_ops = [op for op in ref.symmetries if op.crystal]
        found = images(crystal_ops, ref.time_reversal)
        kind = "crystal"
        if not found:
            found = images([op for op in ref.symmetries if not op.crystal], True)
            kind = "lattice"
        if not found:
            folds.append(Fold(i, -1, "none", 0, "unmatched", np.inf))
            continue
        ranked = sorted((_gap(ref, ours, i, j, nb), j) for j in found)
        gap, j = ranked[0]
        op, s = found[j]
        this = kind
        if kind == "crystal" and op.name == "identity" and s == 1:
            this = "k+G"
        folds.append(Fold(i, j, op.name, s, this, gap,
                          ranked[1][0] if kind == "lattice" and len(ranked) > 1 else None))
    return folds


# --------------------------------------------------------------------------- comparing

def _e(x) -> str:
    return "-" if x is None else f"{x:.2e}"


@dataclass
class Comparison:
    ref: State
    ours: State
    bands: int
    pairs: list
    ref_only: list
    ours_only: list
    folds: list
    #: ``(npairs, nchannel, bands)`` in eV, ours minus pw.x, at the shared points.
    diff: np.ndarray
    floors: tuple

    @property
    def max(self) -> float:
        return float(np.abs(self.diff).max()) if self.diff.size else np.nan

    @property
    def median(self) -> float:
        return float(np.median(np.abs(self.diff))) if self.diff.size else np.nan

    @property
    def occupied_max(self) -> float:
        """The max over the (k, band) that QE converges to ``ethr`` (``wg / wk >= 0.01``)."""
        occ = np.stack([self.ref.occupations[:, i, :self.bands] for i, _ in self.pairs])
        mask = np.abs(occ) >= OCCUPIED
        return float(np.abs(self.diff[mask]).max()) if mask.any() else np.nan

    @property
    def fold_max(self) -> float:
        return max((f.gap for f in self.folds), default=np.nan)

    @property
    def energy_difference(self) -> float:
        return self.ours.energy - self.ref.energy

    @property
    def magnetization_difference(self):
        a, b = self.ours.magnetization, self.ref.magnetization
        if a is None or b is None or np.shape(a) != np.shape(b):
            return None
        return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))

    @property
    def noise(self) -> float | None:
        """The eigenvalue error the two convergences allow, in eV: ``sqrt(accuracy)`` Ry.

        The accuracy is second order in the density error, an eigenvalue first
        order, so the eigenvalues carry about its square root. A reading, held on
        the record's rows (``notes/incompat/xxxiii3.md``): 1e-13 gives 4e-6 eV
        against 1.8e-6 measured, 1e-12 gives 1.4e-5 against 1.6e-5, 1e-10 on
        cobalt 1.4e-4 against 1.7e-4.
        """
        acc = [f.accuracy for f in self.floors if f.accuracy is not None]
        return float(np.sqrt(max(acc)) * RY_TO_EV) if acc else None

    def verdict(self) -> str:
        lines = []
        bad = [f for f in self.folds if f.kind == "unmatched"]
        if bad:
            lines.append(f"{len(bad)} pw.x point(s) reach no point of this code's wedge by any "
                         "operation: the two grids differ, so this is not one calculation.")
        if any(f.kind in ("floor", "converged on a floor") for f in self.floors):
            lines.append("A FLOOR is in force: the comparison means no more than the floor, "
                         "so an agreement here is agreement to the floor, not to conv_thr.")
        if any(f.kind == "not converged" for f in self.floors):
            lines.append("An SCF did not converge: the totals are not comparable beyond its accuracy.")
        floor = any(f.kind in ("floor", "converged on a floor") for f in self.floors)
        if self.noise is not None and np.isfinite(self.max):
            ratio = self.max / self.noise
            if ratio > 10:
                what = "above what the two convergences allow: there is a cause to find"
            elif floor:
                what = "within the floor's noise, which a tighter conv_thr does not lower"
            elif ratio > 3:
                what = "marginal: tighten conv_thr in both codes and look again"
            else:
                what = "at the convergence noise: tighten conv_thr before reading more into it"
            lines.append(f"max |d eps| / noise = {ratio:.1f}, {what}.")
        unreached = sorted(set(self.ours_only) - {f.ours for f in self.folds})
        if unreached:
            lines.append(f"{len(unreached)} point(s) of this code's wedge are no pw.x point's image "
                         f"(indices {unreached}): the two wedges do not cover the same stars.")
        if self.folds and np.isfinite(self.max) and self.fold_max > max(10 * self.max, self.noise or 0):
            lines.append(f"The folded points read {_e(self.fold_max)} eV against {_e(self.max)} at the "
                         "shared ones: a fold does not verify, check the operation or the grids.")
        return "\n".join(lines)

    def table(self) -> str:
        r, o, (fr, fo) = self.ref, self.ours, self.floors
        nf = len([f for f in self.folds if f.kind != "unmatched"])
        flips = len([f for f in self.folds if f.sign == -1])
        mr = "-" if r.magnetization is None else " ".join(f"{x:.7f}" for x in r.magnetization)
        mo = "-" if o.magnetization is None else " ".join(f"{x:.7f}" for x in o.magnetization)
        dm = self.magnetization_difference
        wdiff = max((abs(r.weights[i] - o.weights[j]) for i, j in self.pairs), default=np.nan)
        rows = [
            ("source", Path(r.source).name, Path(o.source).name, ""),
            ("conv_thr (Ry)", _e(r.status.conv_thr), _e(o.status.conv_thr), ""),
            ("iterations", f"{r.status.iterations} ({'converged' if r.status.converged else 'NOT converged'})",
             f"{o.status.iterations} ({'converged' if o.status.converged else ('NOT converged' if o.status.converged is False else 'not recorded')})", ""),
            ("last accuracy (Ry)", _e(r.status.last_accuracy), _e(o.status.last_accuracy), ""),
            ("SCF history", fr.kind, fo.kind, ""),
            ("E (Ry)", f"{r.energy:.10f}", f"{o.energy:.10f}",
             f"{self.energy_difference:+.2e}" + ("" if r.status.converged and o.status.converged
                                                 else " (unconverged)")),
            ("m (mu_B)", mr, mo, _e(dm)),
            ("|m| (mu_B)", "-" if r.absolute_magnetization is None else f"{r.absolute_magnetization:.7f}",
             "-" if o.absolute_magnetization is None else f"{o.absolute_magnetization:.7f}",
             "" if r.absolute_magnetization is None or o.absolute_magnetization is None
             else f"{o.absolute_magnetization - r.absolute_magnetization:+.2e}"),
            ("k-points", str(len(r.k)), str(len(o.k)),
             f"{len(self.pairs)} shared, {len(self.ref_only)} pw.x only, {len(self.ours_only)} ours only"),
            ("weights at shared points", "", "", _e(wdiff)),
            (f"max |d eps|, shared, lowest {self.bands} (eV)", "", "", _e(self.max)),
            (f"median |d eps|, shared, lowest {self.bands} (eV)", "", "", _e(self.median)),
            ("max |d eps|, occupied (wg/wk >= 0.01) (eV)", "", "", _e(self.occupied_max)),
            (f"max |d eps|, {nf} folded ({flips} need k -> -k) (eV)", "", "", _e(self.fold_max)),
            ("eigenvalue noise sqrt(accuracy) (eV)",
             _e(None if fr.accuracy is None else np.sqrt(fr.accuracy) * RY_TO_EV),
             _e(None if fo.accuracy is None else np.sqrt(fo.accuracy) * RY_TO_EV), _e(self.noise)),
        ]
        width = [max(len(row[c]) for row in rows) for c in range(4)]
        head = ("quantity", "pw.x", "defuqumat", "ours - pw.x")
        width = [max(w, len(h)) for w, h in zip(width, head)]
        fmt = "| " + " | ".join(f"{{:{w}}}" for w in width) + " |"
        out = [fmt.format(*head), "|" + "|".join("-" * (w + 2) for w in width) + "|"]
        out += [fmt.format(*row) for row in rows]
        out.append("")
        out.append(f"pw.x:      {fr.text}")
        out.append(f"defuqumat: {fo.text}")
        if self.diff.size:
            p, c, b = np.unravel_index(np.argmax(np.abs(self.diff)), self.diff.shape)
            i = self.pairs[p][0]
            out.append(f"worst shared: k = {np.round(r.k[i], 6).tolist()}, channel {c}, band {b + 1}, "
                       f"d = {self.diff[p, c, b]:+.2e} eV, pw.x occupation {r.occupations[c, i, b]:.3f}")
        for f in self.folds:
            if f.kind == "unmatched":
                out.append(f"unmatched: pw.x k = {np.round(r.k[f.ref], 6).tolist()} reaches no point")
                continue
            line = (f"{f.kind} fold: pw.x k = {np.round(r.k[f.ref], 6).tolist()} -> ours "
                    f"{np.round(o.k[f.ours], 6).tolist()} by {f.operation!r}"
                    f"{' with k -> -k' if f.sign == -1 else ''}: max |d eps| {_e(f.gap)} eV")
            if f.kind == "lattice":
                line += f", runner-up {_e(f.runner_up)}"
            out.append(line)
        verdict = self.verdict()
        if verdict:
            out.append(verdict)
        return "\n".join(out)


def compare(ref: State, ours: State, bands: int | None = None) -> Comparison:
    """``pw.x`` against this code at the shared points, the rest folded and checked.

    ``bands`` defaults to the smaller of the two ``nbnd`` less four, the
    record's convention (22 of 26 on nickel): the top bands of a Davidson block
    are the last to converge, and QE converges an empty one only to
    ``max(5 ethr, 1e-5)`` Ry. When that would cut a band ``pw.x`` occupies
    somewhere (``wg / wk >= 0.01``), every band is kept.
    """
    if ref.eigenvalues.shape[0] != ours.eigenvalues.shape[0]:
        raise ValueError(f"spin channels differ: pw.x {ref.eigenvalues.shape[0]}, "
                         f"defuqumat {ours.eigenvalues.shape[0]}")
    nb = min(ref.eigenvalues.shape[-1], ours.eigenvalues.shape[-1])
    if bands is None:
        filled = np.flatnonzero((np.abs(ref.occupations) >= OCCUPIED).any(axis=(0, 1)))
        bands = nb - 4 if filled.size and nb - 4 > filled.max() else nb
    bands = min(bands, nb)
    pairs, ref_only, ours_only = match_kpoints(ref, ours)
    diff = np.array([ours.eigenvalues[:, j, :bands] - ref.eigenvalues[:, i, :bands]
                     for i, j in pairs]) * RY_TO_EV
    if not pairs:
        diff = np.zeros((0, ref.eigenvalues.shape[0], bands))
    folds = fold_points(ref, ours, ref_only, bands) if ref_only else []
    return Comparison(ref, ours, bands, pairs, ref_only, ours_only, folds, diff,
                      (scf_floor(ref.status), scf_floor(ours.status)))


# --------------------------------------------------------------------------- running

def _value(value) -> str:
    if isinstance(value, bool):
        return ".true." if value else ".false."
    if isinstance(value, (int, float)):
        return repr(value)
    text = str(value)
    if re.fullmatch(r"\.(true|false)\.|[-+]?\d+(\.\d*)?([eEdD][-+]?\d+)?|'.*'|\".*\"", text, re.I):
        return text
    return f"'{text}'"


def set_keywords(text: str, values: dict, namelist: str = "system", replace: bool = False) -> str:
    """The input text with ``values`` written into ``&<namelist>``.

    A key already in the namelist is refused unless ``replace``, so an override
    cannot silently lose to the text's own value (or the reverse).
    """
    head = re.search(rf"^\s*&{namelist}\b.*$", text, re.I | re.M)
    if head is None:
        raise ValueError(f"no &{namelist} namelist in the input")
    end = re.search(r"^\s*/\s*$", text[head.end():], re.M)
    body_end = head.end() + (end.start() if end else len(text) - head.end())
    body = text[head.end():body_end]
    added = []
    for key, value in values.items():
        pattern = re.compile(rf"(?<![\w(]){re.escape(key)}\s*=\s*('[^']*'|\"[^\"]*\"|[^,\s/]+)", re.I)
        if pattern.search(body):
            if not replace:
                raise ValueError(f"{key} is already set in &{namelist}; edit the text instead")
            body = pattern.sub(lambda m: f"{key} = {_value(value)}", body, count=1)
        else:
            added.append(f"    {key} = {_value(value)},")
    insert = ("\n" + "\n".join(added)) if added else ""
    return text[:head.end()] + insert + body + text[body_end:]


def _check_keywords(text: str, values: dict, namelist: str = "system") -> None:
    from defuqumat.io.pwin import parse_pw_input

    seen = parse_pw_input(text).namelists.get(namelist, {})
    for key in values:
        if key.lower() not in {k.lower() for k in seen}:
            raise ValueError(f"{key} did not arrive in &{namelist} of the parsed input")


def run_ours(text: str, *, overrides: dict | None = None, pseudo_dir=None) -> State:
    """This code's SCF on ``text``, with ``overrides`` written into ``&system`` first.

    ``conv_thr``, ``mixing_beta`` and ``electron_maxstep`` come from the text's
    ``&electrons``, as :meth:`Calculator.from_text` adopts them.
    """
    import defuqumat
    from defuqumat import Calculator

    print("defuqumat from", defuqumat.__file__, flush=True)
    if overrides:
        text = set_keywords(text, overrides)
        _check_keywords(text, overrides)
    if pseudo_dir is None:
        match = re.search(r"pseudo_dir\s*=\s*['\"]([^'\"]+)['\"]", text)
        if match is None:
            raise ValueError("no pseudo_dir in the input; pass one")
        pseudo_dir = match.group(1)
    calc = Calculator.from_text(text, pseudo_dir=pseudo_dir)
    scf = calc.get_scf()
    kpoints = calc.calculation.system.kpoints
    moment = None
    if scf.magnetization_vector is not None:
        moment = np.asarray(scf.magnetization_vector, dtype=float)
    elif scf.magnetization is not None:
        moment = np.array([float(scf.magnetization)])
    status = ScfStatus(conv_thr=scf.conv_thr, converged=bool(scf.converged),
                       iterations=int(scf.iterations),
                       accuracy=[float(h["accuracy"]) for h in scf.history if "accuracy" in h],
                       last_accuracy=None if scf.accuracy is None else float(scf.accuracy))
    w = np.asarray(kpoints.weights, dtype=float)
    return State(code="defuqumat", source="run_ours", k=np.asarray(kpoints.coords, dtype=float),
                 weights=w / w.sum(), eigenvalues=np.asarray(scf.eigenvalues_by_spin, dtype=float),
                 energy=float(scf.total_energy), status=status, magnetization=moment,
                 absolute_magnetization=None if scf.absolute_magnetization is None
                 else float(scf.absolute_magnetization))


def run_pwx(text: str, workdir, prefix: str, pwx: str, pseudo_dir=None) -> State:
    """``pw.x`` serial on ``text`` in ``workdir``; returns its state read from the XML.

    ``prefix`` and ``outdir`` (and ``pseudo_dir`` when given) are written into
    ``&control``. ``OMP_NUM_THREADS=1``; the output goes to ``<prefix>.out``.
    """
    import os
    import subprocess

    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    control = {"prefix": prefix, "outdir": f"{workdir}/"}
    if pseudo_dir is not None:
        control["pseudo_dir"] = f"{Path(pseudo_dir).resolve()}/"
    text = set_keywords(text, control, namelist="control", replace=True)
    (workdir / f"{prefix}.in").write_text(text)
    with open(workdir / f"{prefix}.out", "w") as out:
        subprocess.run([pwx, "-in", str(workdir / f"{prefix}.in")], stdout=out, check=True,
                       cwd=workdir, env={**os.environ, "OMP_NUM_THREADS": "1"})
    return read_pwx(workdir / f"{prefix}.save", text_output=workdir / f"{prefix}.out")


# --------------------------------------------------------------------------- CLI

def _pairs(items) -> dict:
    values = {}
    for item in items or ():
        key, _, value = item.partition("=")
        if not _:
            raise SystemExit(f"--set/--both take key=value, got {item!r}")
        values[key.strip()] = value.strip()
    return values


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)

    c = sub.add_parser("compare", help="pw.x's XML against a defuqumat state")
    c.add_argument("pwx", help="the .save directory or data-file-schema.xml(.gz)")
    c.add_argument("--pwx-out", help="pw.x's text output, for the accuracy history")
    c.add_argument("--ours", help="a state saved by run-ours (or the xxxiii3 harness)")
    c.add_argument("--ours-conv-thr", type=float, help="conv_thr of a harness state, in Ry")
    c.add_argument("--input", help="run this code on this input instead of --ours")
    c.add_argument("--set", action="append", help="key=value into &system, this code only")
    c.add_argument("--both", action="append", help="key=value into &system, both codes")
    c.add_argument("--pseudo-dir")
    c.add_argument("--save", help="save this code's state here after --input")
    c.add_argument("--bands", type=int)

    r = sub.add_parser("run-ours", help="this code's SCF, saved as a state")
    r.add_argument("input")
    r.add_argument("--set", action="append")
    r.add_argument("--both", action="append")
    r.add_argument("--pseudo-dir")
    r.add_argument("--save", required=True)

    p = sub.add_parser("run-pwx", help="pw.x serial on the same input")
    p.add_argument("input")
    p.add_argument("--both", action="append")
    p.add_argument("--workdir", required=True)
    p.add_argument("--prefix", required=True)
    p.add_argument("--pwx", default="pw.x")
    p.add_argument("--pseudo-dir")

    args = parser.parse_args(argv)

    def pseudo_dir_of(path, text):
        if args.pseudo_dir is not None:
            return args.pseudo_dir
        match = re.search(r"pseudo_dir\s*=\s*['\"]([^'\"]+)['\"]", text)
        # relative to the input file, as pw.x run from its folder reads it
        return (Path(path).resolve().parent / match.group(1)).resolve() if match else None

    def our_state(path):
        text = Path(path).read_text()
        both = _pairs(args.both)
        if both:
            text = set_keywords(text, both)
        state = run_ours(text, overrides=_pairs(args.set), pseudo_dir=pseudo_dir_of(path, text))
        state.source = str(path)
        if args.save:
            save_state(state, args.save)
        return state

    if args.mode == "run-ours":
        state = our_state(args.input)
        print(f"saved {args.save}: {scf_floor(state.status).text}, E {state.energy:.10f} Ry")
    elif args.mode == "run-pwx":
        text = Path(args.input).read_text()
        if args.both:
            text = set_keywords(text, _pairs(args.both))
        state = run_pwx(text, args.workdir, args.prefix, args.pwx, pseudo_dir_of(args.input, text))
        print(f"pw.x {args.prefix}: {scf_floor(state.status).text}, E {state.energy:.10f} Ry")
    else:
        ref = read_pwx(args.pwx, text_output=args.pwx_out)
        if args.input:
            ours = our_state(args.input)
        elif args.ours:
            ours = load_state(args.ours, conv_thr=args.ours_conv_thr)
        else:
            raise SystemExit("compare needs --ours or --input")
        print(compare(ref, ours, bands=args.bands).table())
    return 0


if __name__ == "__main__":
    sys.exit(main())
