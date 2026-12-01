"""The Raman tensors and the dynamical matrix of a spinor, walked against whole-k.

The plan is ``plans/spinor-raman-walk.md``. The package is not edited: the walked
arm replaces two routing rules from here, ``efield._streams`` (its ``whole_k``
argument is dropped, so the Raman tensors walk) and ``phonon._walk_lacks`` (the
nonmagnetic spinor's line returns ``None``, so the walked response is assembled
a chunk at a time).

Usage::

    probe.py ground  <case> <tag> [flags]     converge the SCF once, save the state
    probe.py whole   <case> <tag> [flags]     memory_mode='speed', every k-point at once
    probe.py walk    <case> <tag> [flags]     memory mode, k_batch = --kb, routing patched
    probe.py piezo   <case> <tag> [flags]     the walked piezoelectric tensor (memory mode,
                                              k_batch = --kb, a host store), no routing patched
    probe.py compare <a.npz> <b.npz>          relative differences of two arms

    --standalone on ``whole`` or ``walk``: the dynamical matrix alone, solved by
    ``dynamical_matrix`` itself (``get_phonons``' route), not from the Raman tensors'
    response. On the walk arm the refusal at ``phonon.py:494`` is narrowed to a
    magnetized spinor in a copy of the function's source, executed in its module.

    flags: --k=2 or --k=2,2,1   unshifted grid          --ecut=12 [--ecutrho=96]
           --noncolin            noncolin = .true.       --kb=1
           --tr2=1e-24 --thr=1e-12   the two stops       --allow  allow_unconverged
           --no-matrix           the Raman tensors only  --swap=old=new (pseudo file)
           --born                born_charges=True, as vibrational_spectrum asks by default
           --out=<dir>           where the .npz go (default: beside this file, out/)
           --wedge               keep the file's own symmetry (default: nosym and noinv)
           --proto               walk arm: the two collinear passes of chunked_phonon.py
                                 replaced by their spinor form (see ``prototype``)
           --real                walk arm: no routing rule replaced, for the code after the
                                 plan's step 3 (the arm then asserts that it walked)
           --device              walk arm: hand the walk a device store (jnp), the store
                                 run_scf returns on a CPU, in place of a host store
           --atoms=0[,1]         the matrix of those atoms only: ``atoms=`` of
                                 ``dynamical_matrix``, on the standalone solve or on the
                                 Raman tensors' kept response
           --mutant=<name>       with --proto, one wrong rule as a control:
                                 mixed-scalar, mixed-transpose (the overlap derivative S'),
                                 sep-scalar, sep-transpose (the frozen energy of pull_us)

Every arm reads the state the ``ground`` arm wrote, so the two routes share one
ground state to the bit. Each arm prints two high-water marks, the cgroup's
``memory.peak`` and ``ru_maxrss``, after the setup and after the step, as
``notes/walk-kpm-sigma/peak.py`` does; run it under a ``systemd-run --scope``
(``tools/local/py1.sh`` here, ``slot.sh`` on D22).
"""
from __future__ import annotations

import os
import re
import resource
import sys
import tempfile
import time
import traceback
import types
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _own_cgroup():
    try:
        with open("/proc/self/cgroup") as handle:
            for line in handle:
                if line.startswith("0::"):
                    return os.path.join("/sys/fs/cgroup",
                                        line.split("::", 1)[1].strip().lstrip("/"))
    except OSError:
        return None
    return None


def peaks():
    """``(cgroup memory.peak, ru_maxrss)`` in MiB; the first is None outside a scope."""
    leaf = _own_cgroup()
    try:
        with open(os.path.join(leaf, "memory.peak")) as handle:
            cgroup = int(handle.read()) / 2**20
    except (OSError, TypeError, ValueError):
        cgroup = None
    return cgroup, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def flag(flags, name, default=None):
    for item in flags:
        if item == f"--{name}":
            return True
        if item.startswith(f"--{name}="):
            return item.split("=", 1)[1]
    return default


OVERLAP_OLD = '''            qq = moved.projectors.qq.astype(psi.dtype)
            becp = jnp.einsum("kgc,skng->sknc", vkb.conj(), occupied)
            return jnp.einsum("skmi,ij,sknj->skmn", becp.conj(), qq, becp)
'''
OVERLAP_NEW = '''            if moved.noncolin:
                # phonon.overlap_derivatives' contraction (phonon.py:1316-1332) on a chunk.
                qq = _probe_qq_mixed(moved).astype(psi.dtype)
                pair = occupied.reshape(occupied.shape[:-1] + (2, vkb.shape[1]))
                becp = jnp.einsum("kgc,sknag->sknac", vkb.conj(), pair)
                return jnp.einsum("skmai,abij,sknbj->skmn", becp.conj(), qq, becp)
            qq = moved.projectors.qq.astype(psi.dtype)
            becp = jnp.einsum("kgc,skng->sknc", vkb.conj(), occupied)
            return jnp.einsum("skmi,ij,sknj->skmn", becp.conj(), qq, becp)
'''
SEPARABLE_OLD = '''        kinetic = _kinetic_energy(psi, moved.kinetic[rows], weights)
        nonlocal_, _ = _projector_energies(
            psi, vkb, moved.projectors.dij, moved.projectors.qq, weights,
            eigenvalues)
        norm = _constraint_energy(psi, vkb, moved.projectors.qq, multipliers)
        return kinetic + nonlocal_ - norm
'''
SEPARABLE_NEW = '''        if moved.noncolin:
            # chunked.py:709-713, the walked Born charges' own spinor branch.
            dvan, qq = _probe_sep(moved)
            kinetic = _kinetic_energy(psi, moved.state_kinetic[rows], weights)
            nonlocal_, _ = _spinor_projector_energies(
                psi, vkb, dvan, qq, weights, eigenvalues)
            norm = _spinor_constraint_energy(psi, vkb, qq, multipliers)
            return kinetic + nonlocal_ - norm
        kinetic = _kinetic_energy(psi, moved.kinetic[rows], weights)
        nonlocal_, _ = _projector_energies(
            psi, vkb, moved.projectors.dij, moved.projectors.qq, weights,
            eigenvalues)
        norm = _constraint_energy(psi, vkb, moved.projectors.qq, multipliers)
        return kinetic + nonlocal_ - norm
'''


_ORIGINAL = {}


def prototype(cp, mutant=None):
    """``chunked_phonon._phonon_passes`` with its two collinear passes given a spinor branch.

    The module's own source, two blocks replaced, executed in the module's
    namespace: the package's files are not touched. ``mutant`` breaks one rule:

    * ``mixed-scalar``: ``1 x qq`` for ``qq_so`` in the overlap derivative (I3's control);
    * ``mixed-transpose``: the spin pair of ``qq_so`` transposed there;
    * ``sep-scalar``: ``1 x qq`` for ``qq_so`` in the frozen energy of ``pull_us``;
    * ``sep-transpose``: the spin pairs of ``dvan_so`` and ``qq_so`` transposed there.
    """
    import inspect

    import jax.numpy as jnp

    from defuqumat.forces import energy

    if "source" not in _ORIGINAL:
        _ORIGINAL["source"] = inspect.getsource(cp._phonon_passes)
    source = _ORIGINAL["source"]
    assert source.count(OVERLAP_OLD) == 1 and source.count(SEPARABLE_OLD) == 1, \
        "chunked_phonon.py moved: the two blocks are not found once each"
    source = source.replace(OVERLAP_OLD, OVERLAP_NEW).replace(SEPARABLE_OLD, SEPARABLE_NEW)

    def scalar(moved):
        qq = jnp.asarray(moved.projectors.qq)
        return jnp.eye(2, dtype=qq.dtype)[:, :, None, None] * qq[None, None]

    def qq_mixed(moved):
        if mutant == "mixed-scalar":
            return scalar(moved)
        if mutant == "mixed-transpose":
            return jnp.swapaxes(jnp.asarray(moved.qq_so), 0, 1)
        return jnp.asarray(moved.qq_so)

    def sep(moved):
        dvan, qq = jnp.asarray(moved.dvan_so), jnp.asarray(moved.qq_so)
        if mutant == "sep-scalar":
            return dvan, scalar(moved).astype(qq.dtype)
        if mutant == "sep-transpose":
            return jnp.swapaxes(dvan, 0, 1), jnp.swapaxes(qq, 0, 1)
        return dvan, qq

    namespace = cp.__dict__
    namespace.update(_probe_qq_mixed=qq_mixed, _probe_sep=sep,
                     _spinor_projector_energies=energy._spinor_projector_energies,
                     _spinor_constraint_energy=energy._spinor_constraint_energy)
    exec(compile(source, "<prototype of chunked_phonon._phonon_passes>", "exec"), namespace)


def compare(path_a, path_b):
    a, b = dict(np.load(path_a)), dict(np.load(path_b))
    for key in sorted(set(a) & set(b)):
        if a[key].shape != b[key].shape or a[key].dtype.kind not in "fc":
            continue
        scale = np.abs(b[key]).max()
        diff = np.abs(a[key] - b[key]).max()
        print(f"{key}: max|a - b| = {diff:.3e}, max|b| = {scale:.6e}, "
              f"relative {diff / scale if scale else float('nan'):.3e}")


def piezo(system, pseudos, state, becsum, options, flags, tag, out):
    """The walked piezoelectric tensor on the saved state.

    No routing is touched: memory mode with ``k_batch = --kb`` and a host store
    walks (``efield._streams``), and the arm asserts that
    ``StreamedField.piezoelectric`` ran once. For the bit identity of a change to
    the shared frozen energy of ``response/chunked.py``.
    """
    import jax.numpy as jnp

    from defuqumat.response import chunked
    from defuqumat.response import piezo as pz
    from defuqumat.scf import Calculation

    kb = int(flag(flags, "kb", "3"))
    calculation = Calculation(system, pseudos, memory_mode="memory", k_batch=kb)
    calls = {"n": 0}
    real = chunked.StreamedField.piezoelectric

    def counted(self, *args, **keywords):
        calls["n"] += 1
        return real(self, *args, **keywords)

    chunked.StreamedField.piezoelectric = counted
    result = types.SimpleNamespace(
        wavefunctions=np.asarray(state["psi"]),
        eigenvalues=np.asarray(state["eigenvalues"]),
        occupations=np.asarray(state["occupations"]),
        density=jnp.asarray(state["density"]), becsum=becsum)
    print(f"{tag}/piezo: nk = {system.kpoints.nk}, k_batch = {calculation.k_batch}, "
          f"noncolin = {calculation.noncolin}, ultrasoft = {calculation.is_ultrasoft}, "
          f"options {options}", flush=True)
    start = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        tensor = pz.piezoelectric_tensor(
            calculation, result, kmesh_warning=False,
            allow_unconverged=bool(flag(flags, "allow")), **options)
    after = peaks()
    e = np.asarray(tensor.e)
    print(f"{tag}/piezo: max|e| = {np.abs(e).max():.12e} in {time.time() - start:.0f} s; "
          f"converged = {tensor.converged}; walked piezoelectric calls = {calls['n']}; "
          f"memory.peak = {after[0]} MiB", flush=True)
    assert calls["n"] == 1, "the piezoelectric tensor did not walk"
    np.savez(out / f"{tag}-piezo-walk{calculation.k_batch}.npz", e=e)


def main():
    arm = sys.argv[1]
    if arm == "compare":
        return compare(sys.argv[2], sys.argv[3])
    case, tag, flags = sys.argv[2], sys.argv[3], sys.argv[4:]
    out = Path(flag(flags, "out", HERE / "out"))
    out.mkdir(parents=True, exist_ok=True)

    import defuqumat

    print("defuqumat from", defuqumat.__file__, flush=True)
    import importlib

    import jax.numpy as jnp

    from defuqumat.io.pwin import read_pw_input
    from defuqumat.pseudo import read_upf
    from defuqumat.scf import Calculation, run_scf
    from defuqumat.system import build_system

    efield = importlib.import_module("defuqumat.response.efield")
    nl = importlib.import_module("defuqumat.response.nonlinear")
    ph = importlib.import_module("defuqumat.response.phonon")
    es = importlib.import_module("defuqumat.response.electrostriction")
    cp = importlib.import_module("defuqumat.response.chunked_phonon")

    root = Path(defuqumat.__file__).resolve().parents[1]
    text = (root / "tests/data/qe" / f"{case}.in").read_text()
    kmesh = flag(flags, "k")
    if kmesh:
        n = kmesh.split(",")
        n = n * 3 if len(n) == 1 else n
        text = re.sub(r"(K_POINTS[^\n]*\n)[^\n]*\n",
                      rf"\g<1> {n[0]} {n[1]} {n[2]} 0 0 0\n", text)
    swap = flag(flags, "swap")
    if swap:
        old, new = swap.split("=")
        text = text.replace(old, new)
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as handle:
        handle.write(text)
    parsed = read_pw_input(handle.name)
    namelist = parsed.namelists["system"]
    if not flag(flags, "wedge"):
        namelist.update({"nosym": True, "noinv": True})
    if flag(flags, "noncolin"):
        namelist["noncolin"] = True
    if flag(flags, "ecut"):
        namelist["ecutwfc"] = float(flag(flags, "ecut"))
        namelist.pop("ecutrho", None)
    if flag(flags, "ecutrho"):
        namelist["ecutrho"] = float(flag(flags, "ecutrho"))
    system = build_system(parsed)
    pseudos = tuple(read_upf(root / "tests/data/pseudo" / s.pseudo_file)
                    for s in system.structure.species)
    state_file = out / f"{tag}-ground.npz"
    options = {"tr2": float(flag(flags, "tr2", "1e-24")),
               "threshold": float(flag(flags, "thr", "1e-12"))}
    allow = bool(flag(flags, "allow"))

    if arm == "ground":
        calculation = Calculation(system, pseudos, memory_mode="speed")
        start = time.time()
        result = run_scf(system, pseudos, calculation=calculation,
                         conv_thr=float(flag(flags, "conv", "1e-12")),
                         max_iterations=300)
        assert result.converged
        psi = np.asarray(result.wavefunctions)
        print(f"{tag}: SCF E = {result.total_energy:.12f} Ry in "
              f"{time.time() - start:.0f} s; nk = {system.kpoints.nk}, "
              f"psi {psi.shape}, noncolin = {calculation.noncolin}, "
              f"nspin_mag = {calculation.nspin_mag}, "
              f"ultrasoft = {calculation.is_ultrasoft}", flush=True)
        becsum = {f"becsum{i}": np.asarray(b)
                  for i, b in enumerate(result.becsum or ()) if b is not None}
        np.savez(state_file, psi=psi, eigenvalues=np.asarray(result.eigenvalues),
                 occupations=np.asarray(result.occupations),
                 density=np.asarray(result.density),
                 nbecsum=len(result.becsum or ()), **becsum)
        return

    state = np.load(state_file)
    becsum = tuple(jnp.asarray(state[f"becsum{i}"]) if f"becsum{i}" in state else None
                   for i in range(int(state["nbecsum"])))
    seen = {"force_constants": 0, "streams": []}
    atoms = flag(flags, "atoms")
    atoms = None if atoms is None else tuple(int(a) for a in atoms.split(","))
    tail = "" if atoms is None else "-atoms" + "".join(map(str, atoms))
    if flag(flags, "device"):
        tail += "-device"
    if arm == "piezo":
        return piezo(system, pseudos, state, becsum, options, flags, tag, out)
    if arm == "whole":
        calculation = Calculation(system, pseudos, memory_mode="speed")
        wavefunctions = jnp.asarray(state["psi"])
    else:
        kb = int(flag(flags, "kb", "1"))
        calculation = Calculation(system, pseudos, memory_mode="memory", k_batch=kb)
        if flag(flags, "device"):
            wavefunctions = jnp.asarray(state["psi"])    # run_scf's store on a CPU
        else:
            wavefunctions = np.asarray(state["psi"])     # a host store walks
        real_streams, real_lacks = efield._streams, ph._walk_lacks

        def streams(calc, store, keep_internals, what="the dielectric response",
                    whole_k=None):
            answer = real_streams(calc, store, keep_internals, what=what, whole_k=None)
            seen["streams"].append((what, whole_k, answer))
            return answer

        def lacks(calc, chosen):
            reason = real_lacks(calc, chosen)
            return None if reason and "spinor" in reason else reason

        if not flag(flags, "real"):
            efield._streams = streams
            if hasattr(ph, "_streams"):
                ph._streams = streams
            ph._walk_lacks = lacks
        real_fc = cp.StreamedDisplacements.force_constants

        def counted(self, *args, **keywords):
            seen["force_constants"] += 1
            return real_fc(self, *args, **keywords)

        cp.StreamedDisplacements.force_constants = counted
        if flag(flags, "proto"):
            prototype(cp, flag(flags, "mutant"))
            print(f"{tag}/{arm}: prototype passes, mutant = {flag(flags, 'mutant')}",
                  flush=True)
    result = types.SimpleNamespace(
        wavefunctions=wavefunctions, eigenvalues=np.asarray(state["eigenvalues"]),
        occupations=np.asarray(state["occupations"]),
        density=jnp.asarray(state["density"]), becsum=becsum)
    nk = system.kpoints.nk
    print(f"{tag}/{arm}: nk = {nk}, psi {state['psi'].shape}, "
          f"k_batch = {calculation.k_batch}, memory_mode = {calculation.memory_mode}, "
          f"noncolin = {calculation.noncolin}, lspinorb = "
          f"{bool(getattr(system, 'lspinorb', False))}, ultrasoft = "
          f"{calculation.is_ultrasoft}, options {options}", flush=True)
    before = peaks()
    print(f"{tag}/{arm}: after the setup, memory.peak = {before[0]} MiB, "
          f"ru_maxrss = {before[1]:.0f} MiB", flush=True)
    saved = {}
    start = time.time()
    if flag(flags, "standalone"):
        if arm == "walk":
            import inspect

            source = inspect.getsource(ph.dynamical_matrix)
            line = "    if streamed and calculation.noncolin:\n"
            # After step 3 the line is narrowed in the package itself, and the
            # bypass of ``_walk_lacks`` above is what admits a regime it names
            # (the card, a subset) for an arm that measures it.
            if not flag(flags, "real") and source.count(line) == 1:
                source = source.replace(
                    line, "    if streamed and calculation.noncolin "
                          "and calculation.nspin_mag == 4:\n")
                exec(compile(source, "<dynamical_matrix, spinor walk admitted>",
                             "exec"), ph.__dict__)
        phonons = ph.dynamical_matrix(
            calculation, wavefunctions, result.eigenvalues, result.density,
            result.becsum, atoms=atoms, **options)
        after = peaks()
        print(f"{tag}/{arm}: standalone matrix max = "
              f"{np.abs(phonons.matrix).max():.12e}, frequencies "
              f"{np.array2string(np.sort(phonons.frequencies), precision=6)} in "
              f"{time.time() - start:.0f} s; converged = {phonons.converged}; "
              f"walked assembly calls = {seen['force_constants']}", flush=True)
        print(f"{tag}/{arm}: after the matrix, memory.peak = {after[0]} MiB, "
              f"ru_maxrss = {after[1]:.0f} MiB", flush=True)
        if arm == "walk":
            assert seen["force_constants"] == 1, "not the walked assembly"
        suffix = "whole" if arm == "whole" else f"walk{calculation.k_batch}"
        np.savez(out / f"{tag}-standalone-{suffix}{tail}.npz",
                 matrix=np.asarray(phonons.matrix),
                 frequencies=np.sort(np.asarray(phonons.frequencies)))
        return
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            raman = nl.raman_tensors(calculation, result, keep_internals=True,
                                     born_charges=bool(flag(flags, "born")),
                                     allow_unconverged=allow, **options)
    except Exception as error:  # noqa: BLE001 - the probe reports where a route stops
        lines = traceback.format_exc().splitlines()
        inside = [i for i, line in enumerate(lines) if "/defuqumat/" in line]
        print(f"{tag}/{arm}: raman FAILED: {type(error).__name__}: "
              f"{str(error).splitlines()[0][:300]}")
        for i in inside[-4:]:
            print("   ", lines[i].strip(), "|", lines[i + 1].strip())
        after = peaks()
        print(f"{tag}/{arm}: at the failure, memory.peak = {after[0]} MiB")
        return
    walked = getattr(raman.displacement, "walked", None) is not None
    after = peaks()
    print(f"{tag}/{arm}: raman max = {np.abs(raman.raman).max():.12e} in "
          f"{time.time() - start:.0f} s; converged = {raman.converged}; "
          f"displacement walked = {walked}", flush=True)
    print(f"{tag}/{arm}: after the Raman tensors, memory.peak = {after[0]} MiB, "
          f"ru_maxrss = {after[1]:.0f} MiB", flush=True)
    if arm == "walk":
        assert walked, "the walked arm took the whole-k route"
    else:
        assert not walked
    saved.update(raman=np.asarray(raman.raman), epsilon=np.asarray(raman.epsilon),
                 displacement_drho=np.asarray(raman.displacement.drho))
    born = getattr(raman.field, "born_charges", None)
    if born is not None:
        saved.update(born=np.asarray(born))
        print(f"{tag}/{arm}: Born charges max = {np.abs(np.asarray(born)).max():.12e}",
              flush=True)
    if not flag(flags, "no-matrix"):
        start = time.time()
        try:
            if walked:
                phonons = ph.dynamical_matrix(
                    calculation, None, result.eigenvalues, result.density,
                    response=raman.displacement, atoms=atoms, **options)
                assert seen["force_constants"] == 1, "not the walked assembly"
            else:
                eigenvalues, psi = es.refined_states(calculation, result)
                phonons = ph.dynamical_matrix(
                    calculation, psi, eigenvalues, result.density, result.becsum,
                    response=raman.displacement, atoms=atoms, **options)
            after = peaks()
            print(f"{tag}/{arm}: matrix max = {np.abs(phonons.matrix).max():.12e}, "
                  f"frequencies {np.array2string(np.sort(phonons.frequencies), precision=6)} "
                  f"in {time.time() - start:.0f} s", flush=True)
            print(f"{tag}/{arm}: after the matrix, memory.peak = {after[0]} MiB, "
                  f"ru_maxrss = {after[1]:.0f} MiB", flush=True)
            saved.update(matrix=np.asarray(phonons.matrix),
                         frequencies=np.sort(np.asarray(phonons.frequencies)))
        except Exception as error:  # noqa: BLE001
            lines = traceback.format_exc().splitlines()
            inside = [i for i, line in enumerate(lines) if "/defuqumat/" in line]
            print(f"{tag}/{arm}: matrix FAILED: {type(error).__name__}: "
                  f"{str(error).splitlines()[0][:300]}")
            for i in inside[-4:]:
                print("   ", lines[i].strip(), "|", lines[i + 1].strip())
    suffix = "whole" if arm == "whole" else f"walk{calculation.k_batch}"
    if flag(flags, "born"):
        suffix += "-born"
    if flag(flags, "mutant"):
        suffix += "-" + flag(flags, "mutant")
    np.savez(out / f"{tag}-{suffix}{tail}.npz", **saved)
    if arm == "walk":
        print(f"{tag}/{arm}: routing seen: {seen['streams']}")


if __name__ == "__main__":
    main()
