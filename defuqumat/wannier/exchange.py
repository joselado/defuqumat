"""The exchange of the magnetic force theorem on two Wannier models, as arrays.

Two collinear Wannier runs on the same trial orbitals give ``H^up(R)`` and
``H^dn(R)``. We read them as one spinor model, ``H = H0 x 1 + B x sigma_z`` with
``B = (H^up - H^dn)/2``, whose exchange field on atom ``a`` is the onsite block
``Delta_a = H^up_aa(0) - H^dn_aa(0)`` under the onsite vertex (the bond vertex, the
default, also turns the elements of the atom to its ligands and its neighbours; see "The
vertex" below). Turning that block of atom ``(a, R)`` by an
angle ``theta`` about ``y`` and nothing else, the second derivative of the band
energy plus the smearing term at fixed electron number is

    d2F / dtheta_a dtheta_b = -X_ab,
    X_ab(q) = -(1/(2 N_k)) sum_k sum_nm F(e^up_nk, e^dn_m,k+q) T^a_nm conj(T^b_nm),
    T^a_nm(k, q) = c^up_nk^+ Delta_a c^dn_m,k+q,      F = (f_n - f_m)/(e_n - e_m),

with ``F = df/de`` for a pair closer than ``DEGENERACY_TOL`` (Ry), the occupations
``f = wgauss((mu - e)/sigma, ngauss)`` of the run's smearing and ``f`` a step for
fixed occupations. ``n`` runs over the up channel and ``m`` over the down one, each
state once. The exchange of ``E = E_0 - sum_pairs J_ij e_i . e_j`` (unit vectors,
each pair once, the convention of ``SublatticeExchange``) is

    J_ab(R) = s_a s_b X_ab(R),       X_ab(R) = (1/N_q) sum_q exp(-2 pi i q.R) X_ab(q),

with ``s_a = +-1`` the sign of the moment of atom ``a`` in the model: ``e_a`` is
``s_a`` times the direction of the turned block, so the curvature in the block
angles is ``-J s_a s_b``. Without ``s_a s_b`` every antiparallel pair has the wrong
sign. ``J_ab(R)`` couples atom ``a`` of the home cell to atom ``b`` of the cell
``R``; ``k``, ``q`` and ``R`` are in crystal units.

**The vertex** (``notes/spin-orbital/stage5/DECISION.md``). In a basis whose functions have
tails on their neighbours, ``H^up - H^dn`` has elements between a metal and its ligands, and
on an oxide they carry more of the restoring torque than the exchange is worth (FeO: -177 meV
per Fe against ``sum_j J s s`` = 108 meV). The onsite vertex keeps them along ``z``; the bond
vertex (the default) turns them with the metal, and shares an element between two sites
half and half, so that in real space a shared element carries ``(e_a + e_b)/2``. With it the
closure leaves only the elements between two ligands unturned. Between Bloch states,

    V_a(k, k+q) = P_a S(k+q) W + W S(k) P_a,      W = P_L + P_M / 2,
    T^a_nm = sum_{mu in a} [conj(c^up_mu,n(k)) (S(k+q) W c^dn(k+q))_mu,m
                            + conj((S(k) W c^up(k))_mu,n) c^dn_mu,m(k+q)],
    M_a = (1/2N) sum_k Tr[V_a(k, k) (rho^up - rho^dn)(k)],

and the placement of ``S(k+q)`` is the one a supercell sees (``tests/unit/test_exchange.py``).

**Why the free energy.** ``phi(e) = f (e - mu) + sigma w1`` has ``phi' = f`` for
every smearing of the code (``dw1/dx = x dw0/dx``), so ``sum phi(e)`` is a spectral
function of ``H`` and its second-order change is the divided difference of ``f``,
the formula above. The internal energy ``sum f e`` has another curvature under a
smearing. The level moves only at second order (a turn has no element inside a
channel), so fixed ``N`` and fixed ``mu`` give the same second derivative.

**The home gauge.** A trial site in another cell (``WannierFunctions.function_cells``,
``t_m``) moves its function; we take ``H~(k) = D^+ H(k) D``, ``D = diag(exp(2 pi i
k.t_m))``, in which function ``m`` of the cell ``R`` sits on its atom in the cell
``R``, so that the onsite block is ``H_mn(t_m - t_n)`` as in
:meth:`~defuqumat.workflows.wannier.WannierFunctions.onsite`.

**The closure.** With every block of ``H^up - H^dn`` in place of ``Delta_b``,
``<m|H^up - H^dn|n> = (e_n - e_m) <m|n>`` cancels the denominator and the sum over
all blocks is ``-M_a``, ``M_a = Tr[Delta_a (rho^up - rho^dn)_aa] / 2``, exactly.
:func:`exchange_sum` returns the three parts (what the sites turn, the onsite blocks of
the ligands, and the rest: every element between atoms under the onsite vertex, the
elements between two ligands under the bond vertex); their sum against ``-M_a`` is a guard
on the implementation, and the parts outside the sites are the restoring torque that the
vertex leaves along ``z``.

References: X. He, N. Helbig, M. J. Verstraete and E. Bousquet, arXiv:2009.01910
(the Wannier form; its Eq. (19) prints the opposite overall sign, see
``notes/spin-orbital/stage5/RECORD.md``); H. Yoon, T. J. Kim, J.-H. Sim, S. W. Jang,
T. Ozaki and M. J. Han, arXiv:1710.07533 (the orbital resolution, whose Eq. A.3 keeps
the indices of the up eigenvectors, and how reliable the theorem is); and for the
plane-wave form that the chi0 check uses, F. L. Durhuus, T. Skovhus and T. Olsen,
arXiv:2204.04169, and T. Skovhus, V. R. Pavizhakumari and T. Olsen, arXiv:2507.11374
(with a Hubbard U).

**Host-side NumPy.** This is a post-processing of a Wannier model, never
differentiated and never on the SCF path, so it is written in NumPy, in the dtype of
the arrays it is given. **Memory**: the eigenvectors are ``2 N_k n_w^2`` complex
numbers; the sum holds ``T`` for every site on a block of k-points,
``n_site n_kb n_w^2`` complex, with ``n_kb`` chosen so that it stays below
``memory`` bytes (256 MB by default), and the result is ``N_q n_site^2``. The bond
vertex adds ``S(k)``, ``S W c^up`` and ``S W c^dn`` (and ``rho_s(k)`` while ``M_a`` is
formed), ``4 N_k n_w^2`` complex in all, so the peak is three times the eigenvectors': 2.0
MB for FeO at 4x4x4 (``n_w`` = 18), 2.0 GB for an 18-function model at 40^3. The time
is ``N_q N_k n_site n_w^2 n_a`` multiplications for the onsite vertex and twice that for
the bond vertex, so an interpolated mesh of ``N`` points costs ``N^2``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from defuqumat.scf.occupations import w0gauss, wgauss

__all__ = ["DEGENERACY_TOL", "ExchangeSum", "block_moments", "exchange_sum", "home_gauge", "mesh_grid",
           "real_space", "orbital_table", "occupations", "fermi_level_for_count"]

#: Ry. A pair closer than this takes ``df/de`` at its mean energy, as
#: ``tddft/spinchi0.py`` does (``_DEGENERACY_TOLERANCE``).
DEGENERACY_TOL = 1.0e-8


def mesh_grid(kpoints, divisions) -> np.ndarray:
    """``(nk, 3)`` integer coordinates of ``kpoints`` on the mesh ``divisions``,
    in ``[0, n)``; refuses a point that is not on the mesh, and a mesh that is not
    whole."""
    div = np.asarray(divisions, dtype=np.int64)
    scaled = np.asarray(kpoints, dtype=float) * div
    grid = np.rint(scaled).astype(np.int64)
    if np.abs(scaled - grid).max() > 1.0e-6:
        raise ValueError("the k-points are not on the uniform mesh of the divisions")
    grid = grid % div
    keys = (grid[:, 0] * div[1] + grid[:, 1]) * div[2] + grid[:, 2]
    if len(np.unique(keys)) != int(np.prod(div)) or len(keys) != int(np.prod(div)):
        raise ValueError("the exchange sum needs the whole uniform mesh, each point once")
    return grid


def _keys(grid, div):
    return (grid[:, 0] * div[1] + grid[:, 1]) * div[2] + grid[:, 2]


def home_gauge(hk, kpoints, function_cells) -> np.ndarray:
    """``D(k)^+ H(k) D(k)``, ``D = diag(exp(2 pi i k . t_m))``: every function on its
    atom in the cell of its index. ``hk`` is ``(nk, nw, nw)``."""
    cells = np.asarray(function_cells, dtype=float)
    phase = np.exp(2j * np.pi * (np.asarray(kpoints, dtype=float) @ cells.T))  # (nk, nw)
    return np.conj(phase)[:, :, None] * np.asarray(hk) * phase[:, None, :]


def occupations(energies, fermi_energy, degauss, ngauss) -> np.ndarray:
    """``f`` in ``[0, 1]``: ``wgauss((mu - e)/sigma, ngauss)``, or a step for
    ``degauss = 0`` (fixed occupations)."""
    e = np.asarray(energies, dtype=float)
    if not degauss:
        return (e < fermi_energy).astype(float)
    return np.asarray(wgauss((fermi_energy - e) / degauss, ngauss), dtype=float)


def _slope(energies, fermi_energy, degauss, ngauss):
    """``df/de``, the weight of a degenerate pair; zero for a step."""
    e = np.asarray(energies, dtype=float)
    if not degauss:
        return np.zeros_like(e)
    return -np.asarray(w0gauss((fermi_energy - e) / degauss, ngauss), dtype=float) / degauss


def fermi_level_for_count(energies, nelec, degauss, ngauss) -> float:
    """The level at which ``sum f / N_k = nelec``; ``energies`` is ``(2, nk, nw)``.
    For a step, the middle of the gap at the count (refused when there is none).

    With a smearing the level is found as the SCF finds it, ``efermig``'s algorithm
    (:func:`~defuqumat.scf.occupations._bisect_fermi`): a Gaussian bisection selects the
    root and Newton refines it on the true count. A bisection on the Methfessel-Paxton
    count itself converges to a crossing where the count rises, which on an insulator is
    at a band edge with a negative occupation (REVIEW-FIXES.md, finding 3)."""
    import jax.numpy as jnp

    from defuqumat.scf.occupations import _bisect_fermi

    e = np.asarray(energies, dtype=float)
    nk = e.shape[1]
    flat = np.sort(e.ravel())
    if not degauss:
        n = int(round(nelec * nk))
        if abs(n - nelec * nk) > 1.0e-6 or n <= 0 or n >= flat.size:
            raise ValueError("fixed occupations need a whole number of states below the level")
        if flat[n] - flat[n - 1] < 1.0e-8:
            raise ValueError("fixed occupations with no gap at the electron count: no single "
                             "level separates the occupied from the empty states")
        return 0.5 * (flat[n - 1] + flat[n])
    rows = e.reshape(-1, e.shape[-1])                         # (2 nk, nw), weights 1/nk
    level = float(_bisect_fermi(jnp.asarray(rows), jnp.full(rows.shape[0], 1.0 / nk),
                                float(nelec), float(degauss), int(ngauss)))
    _warn_several_levels(flat, nelec, nk, degauss, ngauss, level)
    return level


def _warn_several_levels(flat, nelec, nk, degauss, ngauss, level) -> None:
    """Methfessel-Paxton and cold occupations overshoot, so their count is not monotonic in
    the level and can reach the electron count at several levels; the search takes the one
    the Gaussian count selects, as the SCF does. Warn, with the number of levels, when the
    count crosses it more than once on a scan of 201 to 4001 levels (a quarter of the width
    apart while that fits; inside a gap the count is flat and is not counted)."""
    if int(ngauss) in (0, -99):        # Gaussian and Fermi-Dirac are monotonic
        return
    span = (flat[-1] - flat[0]) + 80.0 * degauss
    npts = int(min(4001, max(201, np.ceil(4.0 * span / degauss))))
    grid = np.linspace(flat[0] - 40.0 * degauss, flat[-1] + 40.0 * degauss, npts)
    chunk = max(1, int(2.0e6 // max(flat.size, 1)))
    miss = np.concatenate([occupations(flat[None, :], grid[i:i + chunk, None], degauss,
                                       ngauss).sum(axis=1) / nk
                           for i in range(0, npts, chunk)]) - nelec
    side = np.where(miss > 1.0e-6, 1, np.where(miss < -1.0e-6, -1, 0))
    signed = side[side != 0]
    crossings = int(np.sum(signed[1:] != signed[:-1]))
    if crossings > 1:
        import warnings

        warnings.warn(f"the count of this smearing (ngauss = {ngauss}) reaches {nelec} "
                      f"electrons at {crossings} levels; the sum takes {level:.6f} Ry, the "
                      "one the SCF's search selects. A Gaussian or Fermi-Dirac smearing has "
                      "one level", stacklevel=3)


def _pair_kernel(eu, ed, fu, fd, mu, degauss, ngauss, degenerate=True):
    """``F[..., n, m]`` for up states ``eu[..., n]`` and down states ``ed[..., m]``."""
    de = eu[..., :, None] - ed[..., None, :]
    same = np.abs(de) < DEGENERACY_TOL
    ratio = (fu[..., :, None] - fd[..., None, :]) / np.where(same, 1.0, de)
    if not degenerate:
        return np.where(same, 0.0, ratio)
    limit = _slope(0.5 * (eu[..., :, None] + ed[..., None, :]), mu, degauss, ngauss)
    return np.where(same, limit, ratio)


@dataclass(frozen=True)
class ExchangeSum:
    """What :func:`exchange_sum` returns, in the units of the Hamiltonian.

    ``x[iq, a, b]`` is ``X_ab(q)`` at ``q = qgrid[iq] / divisions`` (Hermitian in
    ``(a, b)``; ``J = s_a s_b X``). ``moments`` is ``Tr (rho^up - rho^dn)_aa`` of
    each site, ``site_energy`` ``M_a``, and ``closure[a]`` the three parts of
    ``sum_beta X_a,beta(q = 0)`` (what the sites turn, the onsite blocks of the
    ligands, the rest), which add up to ``-M_a``; ``M_a`` is that of the vertex. ``nelec`` is the model's
    electron count per cell at the level. The eigen-decomposition in the home
    gauge is kept for :func:`orbital_table`.
    """

    divisions: tuple
    qgrid: np.ndarray
    x: np.ndarray
    moments: np.ndarray
    site_energy: np.ndarray
    closure: np.ndarray
    nelec: float
    fermi_energy: float
    degauss: float
    ngauss: int
    blocks: tuple
    deltas: tuple
    kgrid: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    occupations: np.ndarray
    vertex: str = "onsite"
    weights: np.ndarray | None = None
    #: ``X(V_a, S_ML)``: the part of the restoring torque of each site carried by the
    #: elements of ``H_up - H_dn`` between a site and a ligand, at ``q = 0``.
    ligand_share: np.ndarray | None = None

    @property
    def signs(self) -> np.ndarray:
        return np.sign(self.moments)


def exchange_sum(h_up, h_dn, kpoints, divisions, blocks, fermi_energy, degauss, ngauss, *,
                 ligands=(), vertex: str = "bond", degenerate: bool = True,
                 memory: int = 2 ** 28) -> ExchangeSum:
    """``X_ab(q)`` on the whole mesh, the moments and the closure parts.

    Args:
        h_up, h_dn: ``(nk, nw, nw)`` ``H^sigma(k)`` in the home gauge on the whole
            uniform mesh ``kpoints`` (crystal units) of ``divisions``.
        blocks: one index array per site, the functions of that atom. Its exchange
            field is the mesh average of ``(h_up - h_dn)`` on them, the onsite block
            of the model being diagonalised.
        fermi_energy, degauss, ngauss: the level, the width (0 for a step) and the
            order of the smearing (:func:`~defuqumat.scf.occupations.smearing_order`).
        ligands: index arrays of the onsite blocks that do not turn; the second
            part of the closure, and the functions outside the sites are the ligands
            of the bond vertex whatever is passed here.
        vertex: what an atom turns. ``"bond"`` (the default): its onsite block,
            every element of ``H_up - H_dn`` between it and a ligand, and half of every
            element between it and a site (its own images included), ``V_a(k, k+q) =
            P_a S(k+q) W + W S(k) P_a`` with ``W = P_L + P_M/2``. ``"onsite"``: the
            onsite block alone, the convention of arXiv:2009.01910 and 1710.07533.
        degenerate: ``False`` drops the ``df/de`` branch, for the test that it
            matters.
    """
    hu = np.asarray(h_up)
    hd = np.asarray(h_dn)
    nk, nw, _ = hu.shape
    div = np.asarray(divisions, dtype=np.int64)
    kgrid = mesh_grid(kpoints, divisions)
    index = np.empty(int(np.prod(div)), dtype=np.int64)
    index[_keys(kgrid, div)] = np.arange(nk)

    eu, cu = np.linalg.eigh(hu)
    ed, cd = np.linalg.eigh(hd)
    fu = occupations(eu, fermi_energy, degauss, ngauss)
    fd = occupations(ed, fermi_energy, degauss, ngauss)
    blocks = tuple(np.asarray(b, dtype=np.int64) for b in blocks)
    ligands = tuple(np.asarray(b, dtype=np.int64) for b in ligands)
    split = (hu - hd).mean(axis=0)
    deltas = tuple(split[np.ix_(b, b)] for b in blocks)

    if vertex not in ("bond", "onsite"):
        raise ValueError(f"vertex must be 'bond' or 'onsite', not {vertex!r}")
    sites_mask = np.zeros(nw, dtype=bool)
    for b in blocks:
        sites_mask[b] = True
    # W = P_L + P_M / 2: 1 on a ligand function, 1/2 on a function of any site
    weights = np.where(sites_mask, 0.5, 1.0)
    full = hu - hd                                                    # S(k), (nk, nw, nw)

    rho_u = np.einsum("kin,kn,kjn->ij", cu, fu, cu.conj()) / nk
    rho_d = np.einsum("kin,kn,kjn->ij", cd, fd, cd.conj()) / nk
    spin = rho_u - rho_d
    moments = np.array([np.trace(spin[np.ix_(b, b)]).real for b in blocks])
    if vertex == "onsite":
        site_energy = np.array([0.5 * np.trace(d @ spin[np.ix_(b, b)]).real
                                for b, d in zip(blocks, deltas)])
    else:
        # M_a = (1/2N) sum_k Tr[V_a(k,k) rho_s(k)] = (1/N) sum_k Re sum_{mu in a} (S W rho_s)_mumu
        rho_k = (np.einsum("kin,kn,kjn->kij", cu, fu, cu.conj())
                 - np.einsum("kin,kn,kjn->kij", cd, fd, cd.conj()))
        swr = np.einsum("kij,j,kji->ki", full, weights, rho_k) / nk   # (nk, nw) diagonal
        site_energy = np.array([float(swr[:, b].sum().real) for b in blocks])
    nelec = float((fu.sum() + fd.sum()) / nk)

    ns = len(blocks)
    chunk = max(1, int(memory // max(1, 16 * (ns + 2) * nw * nw)))
    if vertex == "bond":
        # T^a = sum_{mu in a} conj(c_up(k))_mu (S(k+q) W c_dn(k+q))_mu
        #                    + conj(S(k) W c_up(k))_mu c_dn(k+q)_mu
        gd = np.matmul(full * weights[None, None, :], cd)           # S W c_dn, per k
        gu = np.matmul(full * weights[None, None, :], cu)           # S W c_up, per k

    def t_sites(ks, kqs):
        if vertex == "onsite":
            return [np.matmul(l[ks], cd[np.ix_(kqs, b)]) for l, b in zip(left, blocks)]
        return [np.matmul(np.conj(np.swapaxes(cu[np.ix_(np.arange(nk)[ks], b)], 1, 2)),
                          gd[np.ix_(kqs, b)])
                + np.matmul(np.conj(np.swapaxes(gu[np.ix_(np.arange(nk)[ks], b)], 1, 2)),
                            cd[np.ix_(kqs, b)]) for b in blocks]

    # c^up^+ Delta_a on the block does not depend on q: (nk, nw, n_a), once per site
    left = ([np.matmul(np.conj(np.swapaxes(cu[:, b, :], 1, 2)), d) for b, d in zip(blocks, deltas)]
            if vertex == "onsite" else None)
    qgrid = kgrid.copy()
    x = np.zeros((nk, ns, ns), dtype=complex)
    for iq in range(nk):
        kq = index[_keys((kgrid + qgrid[iq]) % div, div)]
        for start in range(0, nk, chunk):
            ks = slice(start, min(nk, start + chunk))
            kqs = kq[ks]
            f = _pair_kernel(eu[ks], ed[kqs], fu[ks], fd[kqs], fermi_energy, degauss, ngauss,
                             degenerate)
            t = t_sites(ks, kqs)
            ft = [f * ti for ti in t]
            for a in range(ns):
                for b_ in range(ns):
                    x[iq, a, b_] += -0.5 / nk * np.vdot(t[b_], ft[a])

    # The closure at q = 0: the sites, the ligand onsite blocks, and the rest -- for the
    # onsite vertex every element between atoms, for the bond vertex the elements with both
    # indices on ligands (P_L S P_L) outside their onsite blocks.
    ligand_part = np.zeros((nw, nw), dtype=split.dtype)
    for b in ligands:
        ligand_part[np.ix_(b, b)] = split[np.ix_(b, b)]
    closure = np.zeros((ns, 3))
    ligand_share = np.zeros(ns)
    site_ligand = (sites_mask[:, None] & ~sites_mask[None, :]) | (~sites_mask[:, None] & sites_mask[None, :])
    for start in range(0, nk, chunk):
        ks = slice(start, min(nk, start + chunk))
        f = _pair_kernel(eu[ks], ed[ks], fu[ks], fd[ks], fermi_energy, degauss, ngauss,
                         degenerate)
        t = np.stack(t_sites(ks, np.arange(nk)[ks]))
        if vertex == "onsite":
            turned = np.zeros((nw, nw), dtype=split.dtype)
            for b in blocks:
                turned[np.ix_(b, b)] = split[np.ix_(b, b)]
            turned = np.broadcast_to(turned, full[ks].shape)
        else:
            lig = ~sites_mask
            turned = full[ks] - full[ks] * (lig[:, None] & lig[None, :])[None]
        rest = full[ks] - turned - ligand_part[None]
        parts = [turned, np.broadcast_to(ligand_part, rest.shape), rest]
        for p, op in enumerate(parts):
            top = np.einsum("kin,kij,kjm->knm", cu[ks].conj(), op, cd[ks])
            closure[:, p] += (-0.5 / nk * np.einsum("knm,aknm,knm->a", f, t, top.conj())).real
        top = np.einsum("kin,kij,kjm->knm", cu[ks].conj(), full[ks] * site_ligand[None], cd[ks])
        ligand_share += (-0.5 / nk * np.einsum("knm,aknm,knm->a", f, t, top.conj())).real
    return ExchangeSum(divisions=tuple(int(n) for n in div), qgrid=qgrid, x=x, moments=moments,
                       site_energy=site_energy, closure=closure, nelec=nelec,
                       fermi_energy=float(fermi_energy), degauss=float(degauss or 0.0),
                       ngauss=int(ngauss), blocks=blocks, deltas=deltas, kgrid=kgrid,
                       eigenvalues=np.stack([eu, ed]), eigenvectors=np.stack([cu, cd]),
                       occupations=np.stack([fu, fd]), vertex=vertex, weights=weights,
                       ligand_share=ligand_share)


def block_moments(result: ExchangeSum, blocks) -> np.ndarray:
    """``Tr (rho^up - rho^dn)`` of the model on each index set of ``blocks``."""
    cu, cd = result.eigenvectors
    fu, fd = result.occupations
    nk = cu.shape[0]
    out = []
    for b in blocks:
        b = np.asarray(b, dtype=np.int64)
        up = np.einsum("kin,kn,kin->", cu[:, b, :].conj(), fu, cu[:, b, :]).real / nk
        dn = np.einsum("kin,kn,kin->", cd[:, b, :].conj(), fd, cd[:, b, :]).real / nk
        out.append(up - dn)
    return np.array(out)


def real_space(x, qgrid, divisions) -> np.ndarray:
    """``X_ab(R) = (1/N_q) sum_q exp(-2 pi i q.R) X_ab(q)`` on the cells ``R = qgrid``
    of the Born-von Karman supercell, ``(nR, ns, ns)`` complex."""
    div = np.asarray(divisions, dtype=float)
    q = np.asarray(qgrid, dtype=float) / div
    phase = np.exp(-2j * np.pi * (q @ np.asarray(qgrid, dtype=float).T))   # (nq, nR)
    return np.einsum("qr,qab->rab", phase, x) / len(q)


def _bond_table(result, a, b, R, contraction, rotations):
    """The table of the bond vertex: each term of ``T^a`` has one index on atom ``a``, and is
    labelled by it (``contraction = "site"``)."""
    if contraction not in ("site", "symmetric"):
        raise ValueError("the bond vertex has one index on the atom in every term, so its "
                         "table is labelled by that index (contraction 'site'); 'up' and "
                         f"'down' are contractions of the onsite vertex, not {contraction!r}")
    div = np.asarray(result.divisions, dtype=np.int64)
    kgrid = result.kgrid
    nk = len(kgrid)
    index = np.empty(int(np.prod(div)), dtype=np.int64)
    index[_keys(kgrid, div)] = np.arange(nk)
    eu, ed = result.eigenvalues
    cu, cd = result.eigenvectors
    fu, fd = result.occupations
    full = (np.einsum("kin,kn,kjn->kij", cu, eu, cu.conj())
            - np.einsum("kin,kn,kjn->kij", cd, ed, cd.conj()))
    w = result.weights
    gu = np.matmul(full * w[None, None, :], cu)
    gd = np.matmul(full * w[None, None, :], cd)
    ba, bb = result.blocks[a], result.blocks[b]
    ua = np.eye(len(ba)) if rotations is None else np.asarray(rotations[0])
    ub = np.eye(len(bb)) if rotations is None else np.asarray(rotations[1])

    def rot(arr, block, u):                      # U^+ on the rows of the block
        return np.einsum("ij,kin->kjn", u.conj(), arr[:, block, :])

    cua, gua, cda, gda = (rot(x_, ba, ua) for x_ in (cu, gu, cd, gd))
    cub, gub, cdb, gdb = (rot(x_, bb, ub) for x_ in (cu, gu, cd, gd))
    r = np.asarray(R, dtype=float)
    table = np.zeros((len(ba), len(bb)), dtype=complex)
    for iq in range(nk):
        q = kgrid[iq]
        kq = index[_keys((kgrid + q) % div, div)]
        phase = np.exp(-2j * np.pi * (q / div) @ r) / nk
        f = _pair_kernel(eu, ed[kq], fu, fd[kq], result.fermi_energy, result.degauss,
                         result.ngauss)
        la = (np.conj(cua)[:, :, :, None] * gda[kq][:, :, None, :]
              + np.conj(gua)[:, :, :, None] * cda[kq][:, :, None, :])
        lb = (np.conj(cub)[:, :, :, None] * gdb[kq][:, :, None, :]
              + np.conj(gub)[:, :, :, None] * cdb[kq][:, :, None, :])
        table += phase * -0.5 / nk * np.einsum("knm,kinm,kjnm->ij", f, la, np.conj(lb))
    return table


def orbital_table(result: ExchangeSum, a: int, b: int, R, contraction: str = "symmetric",
                  rotations=None) -> np.ndarray:
    """The ``(n_a, n_b)`` table of ``X_ab(R)`` over the orbitals of the two sites,
    complex; its sum is ``X_ab(R)``.

    The four orbital indices are ``mu nu`` on ``a`` and ``kappa lambda`` on ``b`` in
    ``T^a conj(T^b) = [conj(c^up_mu) Delta_a[mu, nu] c^dn_nu] [conj(c^dn_lambda)
    Delta_b[lambda, kappa] c^up_kappa]``. ``"up"`` keeps ``(mu, kappa)``, the indices of
    the up eigenvectors, and sums the others (arXiv:1710.07533, Eq. A.3); ``"down"``
    keeps ``(nu, lambda)``; ``"symmetric"`` is their mean, which does not depend on
    which channel is called up. ``rotations`` is ``None`` (the functions as they are)
    or a pair of unitaries ``(U_a, U_b)`` whose columns are the new orbitals on the old
    ones. The resolution depends on both the contraction and the basis.
    """
    if result.vertex == "bond":
        return _bond_table(result, a, b, R, contraction, rotations)
    if contraction not in ("up", "down", "symmetric"):
        raise ValueError(f"contraction must be 'up', 'down' or 'symmetric', not {contraction!r}")
    div = np.asarray(result.divisions, dtype=np.int64)
    kgrid = result.kgrid
    nk = len(kgrid)
    index = np.empty(int(np.prod(div)), dtype=np.int64)
    index[_keys(kgrid, div)] = np.arange(nk)
    ba, bb = result.blocks[a], result.blocks[b]
    da, db = result.deltas[a], result.deltas[b]
    ua = np.eye(len(ba)) if rotations is None else np.asarray(rotations[0])
    ub = np.eye(len(bb)) if rotations is None else np.asarray(rotations[1])
    da = ua.conj().T @ da @ ua
    db = ub.conj().T @ db @ ub
    eu, ed = result.eigenvalues
    cu, cd = result.eigenvectors
    fu, fd = result.occupations
    cua = np.einsum("ij,kin->kjn", ua.conj(), cu[:, ba, :])     # U^+ c on the block
    cub = np.einsum("ij,kin->kjn", ub.conj(), cu[:, bb, :])
    cda = np.einsum("ij,kin->kjn", ua.conj(), cd[:, ba, :])
    cdb = np.einsum("ij,kin->kjn", ub.conj(), cd[:, bb, :])
    r = np.asarray(R, dtype=float)
    up = np.zeros((len(ba), len(bb)), dtype=complex)
    down = np.zeros_like(up)
    for iq in range(nk):
        q = kgrid[iq]
        kq = index[_keys((kgrid + q) % div, div)]
        phase = np.exp(-2j * np.pi * (q / div) @ r) / nk
        f = _pair_kernel(eu, ed[kq], fu, fd[kq], result.fermi_energy, result.degauss,
                         result.ngauss)
        if contraction in ("up", "symmetric"):
            left = cua.conj()[:, :, :, None] * np.einsum("ij,kjm->kim", da, cda[kq])[:, :, None, :]
            right = cub[:, :, :, None] * np.einsum("ij,kjm->kim", db, cdb[kq]).conj()[:, :, None, :]
            up += phase * -0.5 / nk * np.einsum("knm,kinm,kjnm->ij", f, left, right)
        if contraction in ("down", "symmetric"):
            left = np.einsum("ij,kjn->kin", da, cua).conj()[:, :, :, None] * cda[kq][:, :, None, :]
            right = cdb[kq].conj()[:, :, None, :] * np.einsum("ij,kjn->kin", db, cub)[:, :, :, None]
            down += phase * -0.5 / nk * np.einsum("knm,kinm,kjnm->ij", f, left, right)
    if contraction == "up":
        return up
    if contraction == "down":
        return down
    return 0.5 * (up + down)
