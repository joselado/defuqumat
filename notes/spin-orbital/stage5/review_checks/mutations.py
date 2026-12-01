"""Mutation check of tests/unit/test_exchange.py (the review of Stage 5, 2026-11-30).

Each mutation is one textual change of ``defuqumat/wannier/exchange.py`` (or of
``defuqumat/workflows/exchange.py``), loaded in place of the module, and the unit file is run
against it. A mutation that leaves every test green is a defect the file cannot see.

Run from the worktree root:
    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage5/review_checks/mutations.py [names]

``MUT_TEST=test_exchange_workflow.py`` runs the named mutations against the other fast file.
"""

import importlib
import io
import contextlib
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
SUM = ROOT / "defuqumat" / "wannier" / "exchange.py"
FLOW = ROOT / "defuqumat" / "workflows" / "exchange.py"
SITE = ROOT / "defuqumat" / "tddft" / "siteexchange.py"

#: MUT_TEST=test_exchange_workflow.py runs a mutation against the other fast file
TEST_FILE = __import__("os").environ.get("MUT_TEST", "test_exchange.py")

SWAP_OLD = '''        return [np.matmul(np.conj(np.swapaxes(cu[np.ix_(np.arange(nk)[ks], b)], 1, 2)),
                          gd[np.ix_(kqs, b)])
                + np.matmul(np.conj(np.swapaxes(gu[np.ix_(np.arange(nk)[ks], b)], 1, 2)),
                            cd[np.ix_(kqs, b)]) for b in blocks]'''
# S(k) on the side of the down state, S(k+q) on the side of the up state
SWAP_NEW = '''        sw = full * weights[None, None, :]
        g1 = np.matmul(sw[ks], cd[kqs])
        g2 = np.matmul(sw[kqs], cu[ks])
        return [np.matmul(np.conj(np.swapaxes(cu[np.ix_(np.arange(nk)[ks], b)], 1, 2)),
                          g1[:, b, :])
                + np.matmul(np.conj(np.swapaxes(g2[:, b, :], 1, 2)),
                            cd[np.ix_(kqs, b)]) for b in blocks]'''

MUTATIONS = {
    # name: (file, old, new)
    "placement of S(k+q) and S(k) swapped": (SUM, SWAP_OLD, SWAP_NEW),
    "site-site elements whole to each site (W = 1)": (
        SUM, "weights = np.where(sites_mask, 0.5, 1.0)", "weights = np.where(sites_mask, 1.0, 1.0)"),
    "site-ligand elements half (the probe, W = 1/2)": (
        SUM, "weights = np.where(sites_mask, 0.5, 1.0)", "weights = np.where(sites_mask, 0.5, 0.5)"),
    "real_space with exp(+2 pi i q.R)": (
        SUM, "phase = np.exp(-2j * np.pi * (q @ np.asarray(qgrid, dtype=float).T))   # (nq, nR)",
        "phase = np.exp(+2j * np.pi * (q @ np.asarray(qgrid, dtype=float).T))   # (nq, nR)"),
    "home gauge with D and D^+ exchanged": (
        SUM, "return np.conj(phase)[:, :, None] * np.asarray(hk) * phase[:, None, :]",
        "return phase[:, :, None] * np.asarray(hk) * np.conj(phase)[:, None, :]"),
    "X_ab transposed": (
        SUM, "x[iq, a, b_] += -0.5 / nk * np.vdot(t[b_], ft[a])",
        "x[iq, a, b_] += -0.5 / nk * np.vdot(t[a], ft[b_])"),
    "df/de with the wrong sign": (
        SUM, "return -np.asarray(w0gauss((fermi_energy - e) / degauss, ngauss), dtype=float) / degauss",
        "return np.asarray(w0gauss((fermi_energy - e) / degauss, ngauss), dtype=float) / degauss"),
    "k - q in place of k + q": (
        SUM, "kq = index[_keys((kgrid + qgrid[iq]) % div, div)]\n        for start",
        "kq = index[_keys((kgrid - qgrid[iq]) % div, div)]\n        for start"),
    "M_a of the bond vertex without W": (
        SUM, 'swr = np.einsum("kij,j,kji->ki", full, weights, rho_k) / nk',
        'swr = np.einsum("kij,j,kji->ki", full, np.ones_like(weights), rho_k) / nk'),
    "prefactor 1/4 in place of 1/2 (sum and closure)": (
        SUM, "-0.5 / nk", "-0.25 / nk"),
    "jq with exp(-2 pi i q.R)": (
        FLOW, "phase = np.exp(2j * np.pi * (q @ np.asarray(r, dtype=float)))",
        "phase = np.exp(-2j * np.pi * (q @ np.asarray(r, dtype=float)))"),
    "self term left in jq_mesh": (
        FLOW, 'jq = jq - np.einsum("a,ab->ab", self_term, np.eye(len(signs)))[None]', "jq = jq"),
    "ligand share on the site-site elements": (
        SUM, "full[ks] * site_ligand[None], cd[ks])",
        "full[ks] * (sites_mask[:, None] & sites_mask[None, :])[None], cd[ks])"),
    "exchange_result without s_a s_b (J(R) and J(q))": (
        FLOW, 'j_r = np.einsum("a,b,rab->rab", signs, signs, x_r)\n', 'j_r = x_r\n',
        'jq = np.einsum("a,b,qab->qab", signs, signs, model.x)\n', 'jq = model.x\n'),
    "exchange_result without s_a s_b on J(R) only": (
        FLOW, 'j_r = np.einsum("a,b,rab->rab", signs, signs, x_r)\n', 'j_r = x_r\n'),
    "orbital_resolved without s_a s_b": (
        FLOW, "return self.signs[ia] * self.signs[ib] * table.real", "return table.real"),
    # the fixes of 2026-11-30 (the fix log at the end of REVIEW.md)
    "exchange_from_response without the conjugation": (
        SITE, "return -volume * (np.conj(m) if conjugate else m)", "return -volume * m"),
    "exchange_from_response with +Omega": (
        SITE, "return -volume * (np.conj(m) if conjugate else m)",
        "return volume * (np.conj(m) if conjugate else m)"),
    "exchange_from_wannier without the home gauge": (
        FLOW, "hu = home_gauge(raw_mesh(up, up.kpoints), up.kpoints, up.function_cells)",
        "hu = raw_mesh(up, up.kpoints)",
        "hd = home_gauge(raw_mesh(down, down.kpoints), down.kpoints, down.function_cells)",
        "hd = raw_mesh(down, down.kpoints)"),
    # the fixes of the read of the fixes (2026-12-01)
    "columns: a contiguous slice from the first kept band of the model": (
        FLOW, "return _kept_bands(w)[start:start + w.num_wann]",
        "return _kept_bands(w)[start] + np.arange(w.num_wann)"),
    "columns: below dropped": (
        FLOW, "return _kept_bands(w)[start:start + w.num_wann]",
        "return _kept_bands(w)[:w.num_wann]"),
    "warning scan with the zeros of a gap counted": (
        SUM, "signed = side[side != 0]", "signed = side"),
    "level by a bisection on the true count": (
        SUM, "level = float(_bisect_fermi(jnp.asarray(rows), jnp.full(rows.shape[0], 1.0 / nk),",
        "level = float(__import__('defuqumat.scf.occupations', fromlist=['x'])._bisect("
        "jnp.asarray(rows), jnp.full(rows.shape[0], 1.0 / nk),"),
    "no rank guard": (
        FLOW, "            if rank < min_projection_rank:", "            if False:"),
    "bond table without the second term": (
        SUM, '''        la = (np.conj(cua)[:, :, :, None] * gda[kq][:, :, None, :]
              + np.conj(gua)[:, :, :, None] * cda[kq][:, :, None, :])''',
        '''        la = 2 * (np.conj(cua)[:, :, :, None] * gda[kq][:, :, None, :])'''),
}


def load(path, name, *pairs):
    text = path.read_text()
    for o, n in zip(pairs[0::2], pairs[1::2]):
        assert text.count(o) >= 1, (name, "the text to mutate was not found")
        text = text.replace(o, n)
    module = types.ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = name.rpartition(".")[0]
    sys.modules[name] = module
    exec(compile(text, str(path), "exec"), module.__dict__)
    return module


class Collect:
    def __init__(self):
        self.failed = []
        self.passed = 0

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            if report.failed:
                self.failed.append(report.nodeid.split("::", 1)[1])
            elif report.passed:
                self.passed += 1
        elif report.failed:
            self.failed.append(report.nodeid.split("::", 1)[1] + " (setup)")


def run(name):
    path, *pairs = MUTATIONS[name]
    for key in [k for k in sys.modules if k.endswith(("test_exchange", "test_exchange_workflow"))
                or k in ("defuqumat.wannier.exchange", "defuqumat.workflows.exchange",
                         "defuqumat.tddft.siteexchange")]:
        del sys.modules[key]
    import defuqumat.tddft
    import defuqumat.wannier
    import defuqumat.workflows
    if path == SITE:
        importlib.import_module("defuqumat.wannier.exchange")
        importlib.import_module("defuqumat.workflows.exchange")
        defuqumat.tddft.siteexchange = load(SITE, "defuqumat.tddft.siteexchange", *pairs)
    elif path == SUM:
        mod = load(SUM, "defuqumat.wannier.exchange", *pairs)
        defuqumat.wannier.exchange = mod
        importlib.import_module("defuqumat.workflows.exchange")
    else:
        importlib.import_module("defuqumat.wannier.exchange")
        mod = load(FLOW, "defuqumat.workflows.exchange", *pairs)
        defuqumat.workflows.exchange = mod
    collect = Collect()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        pytest.main([str(ROOT / "tests" / "unit" / TEST_FILE), "-q", "-p", "no:cacheprovider",
                     "-m", "not slow", "--no-header"], plugins=[collect])
    return collect


if __name__ == "__main__":
    import defuqumat
    print("defuqumat from", defuqumat.__file__)
    names = sys.argv[1:] or list(MUTATIONS)
    for name in names:
        c = run(name)
        verdict = "SURVIVES" if not c.failed else f"killed by {len(c.failed)}"
        print(f"\n== {name}: {verdict} ({c.passed} passed)")
        for f in c.failed:
            print("     ", f)
        sys.stdout.flush()
