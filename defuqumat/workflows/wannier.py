"""``run_wannier``: maximally localized Wannier functions from a converged density.

This is the ``pw.x`` nscf, ``pw2wannier90.x`` and ``wannier90.x`` sequence in one
call. The states are solved at fixed density on the whole uniform mesh
(Wannier90 needs every k-point, as ``pw2wannier90`` needs an nscf with no
symmetry), the overlaps ``M`` and projections ``A`` are built from them
(:mod:`defuqumat.wannier.matrices`), and the engine
(:mod:`defuqumat.wannier.engine`) disentangles a subspace when there are more
bands than functions and then minimises the spread
(Marzari and Vanderbilt, PRB 56, 12847 (1997); Souza, Marzari and Vanderbilt,
PRB 65, 035109 (2001); Mostofi et al., Comput. Phys. Commun. 185, 2309 (2014)).

**Units.** The engine runs in Wannier90's own units, angstrom and eV, so that
its tolerances (``conv_tol`` in A^2, ``kmesh_tol`` in 1/A) and the windows mean
what they mean in a ``.win`` file; the result converts back to bohr and Ry, and
gives each length in angstrom beside it. ``zona`` is in 1/bohr, as
``pw2wannier90`` reads it.

**Spinors** (``noncolin``, with and without ``lspinorb``; ``notes/incompat/
wannier-spinor.md``): the projection lines are read with Wannier90's
``spinors = .true.``, so ``Pt:d`` gives each orbital twice, spin up then spin
down along ``z``, and ``(u)``/``(d)`` keeps one; the trial orbital is
``|g> x |chi_s>`` with ``chi`` the eigenvector of ``sigma_z``, which is
``pw2wannier90``'s ``spin_z_pos`` and ``spin_z_neg`` branches (``[0,0,1]`` and
``[0,0,-1]``). ``A`` and ``M`` were compared with ``pw2wannier90.x`` with the
coupling on norm-conserving trigonal selenium, ultrasoft and PAW fcc platinum
and magnetic norm-conserving fcc nickel (moment along z); without it, silicon's
spinor functions are its scalar ones twice (an identity). **Refused**, by name, before
any state is solved: a spin spiral (its two components live on the spheres of
``k + q/2`` and ``k - q/2``, and ``M`` between them was never built), another
quantisation axis (``pw2wannier90`` builds the down spinor of a general axis
differently in its norm-conserving and its ultrasoft path, so there is nothing
consistent to check against), ``projections="auto"`` and ``"scdm"`` on spinor
states, and the site symmetry (a spinor transforms under the double group). Also
refused: ``gamma_only``. At ``nspin = 2`` one channel is
wannierised at a time, ``spin = 0`` or ``1``, as ``pw2wannier90``'s
``spin_component``.

**SCDM** (``projections="scdm"``, P165): the trial functions are the columns of
the (weighted) density matrix that a QR factorisation with pivoting selects at
Gamma, ``pw2wannier90``'s ``scdm_proj`` (:mod:`defuqumat.wannier.scdm`), with
``mu`` and ``sigma`` from the projectability when they are not given.

**Symmetry** (P164; the default since P166): the Wannier functions are made to
transform under every operation of the run's space group exactly as the trial
orbitals do (Sakuma, PRB 87, 235109 (2013); Wannier90's ``site_symmetry``),
with ``D`` and ``d`` from :mod:`defuqumat.wannier.dmatrix` and the constraint
imposed by :mod:`defuqumat.wannier.sitesym`. The group is the one the SCF used,
``system.symmetry_group(nosym=system.nosym)``; with ``nosym`` it is the identity
and the option changes nothing. Time reversal is not imposed. A frozen set is
carried (P164b, which Wannier90 refuses): an energy window ``dis_froz``, or the
frozen states of ``projections="auto"``, whose selection is then made at one
point of each star and copied to the rest. Refused with it: spinor states (the
double group is not carried; the default then runs free with a warning), a magnetic group
(an operation that needs time reversal, a collinear spin flip included),
projections given as a name other than ``"auto"``, a frozen set that carries an
irrep the trial orbitals do not, and ``exclude_bands`` given by hand.

**The default** (P166, the user's decision of 2026-11-05) is ``symmetry=None``:
the group is imposed when the input allows it, and otherwise the run is the free
one with a warning that names the reason, recorded on
:attr:`WannierFunctions.symmetry_fallback`. A reason found before the states are
solved (SCDM, ``precond``, ``exclude_bands`` by hand, a magnetic group) skips the
symmetric route at once. One found after (a
:class:`~defuqumat.wannier.sitesym.SiteSymmetryError` from the ``D``
matrices, the symmetric selection of ``"auto"`` or the engine: trial orbitals
that are not a representation, a cut multiplet, a frozen set whose irreps the
trial orbitals lack, a set that differs along a star) redoes the run without
symmetry from the matrices in hand, the automatic selection included; that
exception type and no other is caught. ``symmetry=True`` makes every one of them
an error, as before P166, and ``symmetry=False`` never builds the group. A group
of the identity alone (``nosym``) imposes nothing and says nothing.
"""

from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass, field

import numpy as np

from defuqumat.units import BOHR_TO_ANGSTROM, RY_TO_EV

__all__ = ["run_wannier", "WannierFunctions", "uniform_mesh"]

#: The gap below which two bands are one multiplet for the projectability
#: decisions, Ry, before :func:`~defuqumat.solvers.davidson.resolve_degeneracy_tol`
#: raises it to what the solve promises.
PAO_DEGENERACY_TOL = 1.0e-6


def uniform_mesh(divisions) -> np.ndarray:
    """The Gamma-centred mesh in crystal coordinates, the last index fastest
    (Wannier90's ``kmesh.pl`` order)."""
    n1, n2, n3 = (int(n) for n in divisions)
    grid = np.stack(np.meshgrid(np.arange(n1), np.arange(n2), np.arange(n3), indexing="ij"),
                    axis=-1).reshape(-1, 3)
    return grid / np.array([n1, n2, n3], dtype=float)


@dataclass(frozen=True)
class WannierFunctions:
    """Maximally localized Wannier functions and the model they define.

    Lengths are in bohr and energies in Ry; the ``*_angstrom`` and ``*_ev``
    properties convert. ``centres`` are cartesian; ``spreads`` are
    ``<r^2> - <r>^2`` of each function, and ``omega_i + omega_d + omega_od``
    is their sum ``omega_total``. ``omega_i`` is the gauge-invariant part,
    fixed by the subspace; the minimisation lowers ``omega_d + omega_od``.

    ``u_matrix`` is ``(nk, num_bands, num_wann)``: ``|w_nk> = sum_m
    |psi_mk> u[k, m, n]``, the disentanglement and the rotation together.
    ``hoppings`` is ``H_mn(R)`` in Ry on the lattice vectors ``rvectors``
    (crystal units, ``degeneracy`` each).
    """

    num_wann: int
    num_bands: int
    centres: np.ndarray
    spreads: np.ndarray
    omega_i: float
    omega_d: float
    omega_od: float
    kpoints: np.ndarray
    divisions: tuple
    eigenvalues: np.ndarray
    u_matrix: np.ndarray
    rvectors: np.ndarray
    degeneracy: np.ndarray
    hoppings: np.ndarray
    lattice: np.ndarray
    disentangled: bool
    converged: bool
    iterations: int
    spin: int | None = None
    #: Wannier90's layout, kept so that :meth:`write_w90` can hand them over:
    #: ``M[m, n, nn, k]``, ``A[m, n, k]``, and the neighbour tables; with
    #: ``symmetry=True`` also the :class:`~defuqumat.wannier.sitesym.SymmetryData`
    #: of the ``.dmn`` file.
    mmn: np.ndarray = field(default=None, repr=False)
    amn: np.ndarray = field(default=None, repr=False)
    nnlist: np.ndarray = field(default=None, repr=False)
    nncell: np.ndarray = field(default=None, repr=False)
    ws_shifts: tuple | None = field(default=None, repr=False)
    #: ``exclude_bands`` in force, Wannier90's 1-based indices of the solved bands.
    excluded_bands: tuple = ()
    #: How many bands the fixed-density solve kept (``num_bands`` plus the excluded).
    solved_bands: int | None = None
    #: ``projections = "auto"`` only. ``(nk, num_bands)``: the projectability
    #: ``p_mk`` onto the orthonormalised pseudo-atomic orbitals, averaged over each
    #: degenerate multiplet (rule D4: the per-band value is not invariant under
    #: the eigensolver's rotation inside a multiplet), and the outer and
    #: frozen sets the disentanglement used; ``edge`` the Fermi level of a metal or
    #: the conduction band minimum of an insulator, Ry; ``projection_labels`` one
    #: name per function, ``"Si1 3S:s"``; ``semicore`` what the semicore test found.
    projectability: np.ndarray | None = field(default=None, repr=False)
    outer: np.ndarray | None = field(default=None, repr=False)
    frozen: np.ndarray | None = field(default=None, repr=False)
    edge: float | None = None
    projection_labels: tuple = ()
    semicore: str | None = None
    #: ``projections = "auto"``: the Wannier90 projection line of each function's
    #: angular part, for :meth:`write_w90`.
    projection_lines: tuple = field(default=(), repr=False)
    #: ``symmetry=True``: the site-symmetry data imposed, for :meth:`write_w90`.
    site_symmetry: object = field(default=None, repr=False)
    #: The number of space-group operations imposed (1: none).
    nsym: int = 1
    #: ``symmetry=None`` only: why the group was not imposed (the warning's
    #: reason), ``None`` when it was, when the group is the identity alone, and
    #: with ``symmetry=False``.
    symmetry_fallback: str | None = None
    #: ``projections = "scdm"``: the :class:`~defuqumat.wannier.scdm.SCDMChoice`,
    #: the weights ``mu`` and ``sigma`` used (eV), the fit they came from and the
    #: grid points the column selection picked.
    scdm: object = field(default=None, repr=False)
    #: Whether the states were spinors (``noncolin``): each function is then a
    #: two-component spinor, and ``write_w90`` writes ``spinors = .true.``.
    spinors: bool = False
    #: The trial orbital of each function (given lines or pseudo-atomic
    #: orbitals; empty for SCDM), with its ``l``, ``mr``, frame and radial part.
    trial: tuple = field(default=(), repr=False)
    #: The atom (0-based) on whose site each function's trial orbital sits, -1
    #: for a site that is not an atom, and the lattice vector from that atom to
    #: the site, ``(num_wann, 3)``.
    function_atoms: tuple = ()
    function_cells: np.ndarray | None = field(default=None, repr=False)
    #: The species symbol of each atom of the cell, for the labels.
    atom_symbols: tuple = ()
    #: ``keep_states=True`` only: the :class:`~defuqumat.topology.states.PlaneWaveStates`
    #: of the solved bands (``solved_bands`` of them, the excluded ones included), with
    #: their projections, for an overlap between two sets (the up and the down channel
    #: of :func:`~defuqumat.workflows.exchange.spin_overlap`). ``N_k n_solve n_pw``
    #: complex numbers plus the projectors of an augmented dataset.
    states: object = field(default=None, repr=False)
    #: The rank of the projection: the smallest ``s_min / s_max`` over the mesh of the
    #: singular values of ``A_mn(k) = <psi_mk|g_n>`` on the bands of the outer window,
    #: and the mesh point (index into :attr:`kpoints`) where it is reached. The Loewdin
    #: step ``U = Z V^+`` gives every singular direction the weight one, so a value at
    #: the noise of the solve means that the kept bands carry an irrep the trial
    #: orbitals do not, or more often than they do, and a projection-only set takes
    #: that direction from round-off (notes/spin-orbital/stage5/REVIEW-FIXES.md).
    projection_rank: float = float("nan")
    projection_rank_point: int = -1

    @property
    def omega_total(self) -> float:
        return self.omega_i + self.omega_d + self.omega_od

    @property
    def centres_angstrom(self) -> np.ndarray:
        return self.centres * BOHR_TO_ANGSTROM

    @property
    def spreads_angstrom2(self) -> np.ndarray:
        return self.spreads * BOHR_TO_ANGSTROM ** 2

    def spread_terms_angstrom2(self) -> dict:
        """``omega_i``, ``omega_d``, ``omega_od`` and the total in A^2, as
        ``wannier90.x`` prints them."""
        a2 = BOHR_TO_ANGSTROM ** 2
        return {"omega_i": self.omega_i * a2, "omega_d": self.omega_d * a2,
                "omega_od": self.omega_od * a2, "omega_total": self.omega_total * a2}

    def bands(self, kpoints) -> np.ndarray:
        """``(nk, num_wann)`` interpolated band energies in Ry at crystal ``kpoints``."""
        from defuqumat.wannier.interpolation import interpolate

        shifted, count = (None, None) if self.ws_shifts is None else self.ws_shifts
        values, _ = interpolate(np.asarray(kpoints, dtype=float), self.rvectors,
                                self.degeneracy, self.hoppings, shifted, count)
        return values

    def bands_ev(self, kpoints) -> np.ndarray:
        return self.bands(kpoints) * RY_TO_EV

    def onsite(self, atom: int):
        """The ``R = 0`` block of ``H`` on the functions of ``atom`` (0-based).

        An :class:`~defuqumat.wannier.onsite.OnsiteBlock`: the functions whose
        trial orbitals sit on that atom, in the order of the set, their orbital
        names, and ``H_mn = <w_m|H|w_n>`` in Ry with both functions on the atom.
        When the sites of two functions of the atom were given in different cells,
        the element is ``H_mn(R)`` at ``R = t_m - t_n``, read modulo the mesh: the
        hoppings are the discrete transform ``(1/N_k) sum_k e^{-ik.R} H(k)``, which
        is periodic in ``R`` with the supercell of the mesh, so every image of that
        vector holds the same number, and it is the onsite element of the functions
        as the mesh defines them. At ``nspin = 2`` it is the block of this set's
        channel, :attr:`spin`; the other channel is the other run, and
        :meth:`same_functions_as` checks that the two pair like with like.
        ``.rotated(frame)`` gives the block in local axes. Refused by name: an
        index that is not an atom of the cell, an atom with no function, and SCDM
        functions, which have no trial orbitals.
        """
        from defuqumat.wannier.onsite import (
            OnsiteBlock,
            angular_expansion,
            function_names,
            radial_keys,
        )

        if not self.trial:
            raise ValueError("an onsite block needs the trial orbital of each function, to know "
                             "which atom it belongs to; SCDM functions have none")
        nat = len(self.atom_symbols)
        if isinstance(atom, bool) or int(atom) != atom or not 0 <= int(atom) < nat:
            raise ValueError(f"atom = {atom!r} is not an atom of the cell: give a 0-based index "
                             f"from 0 to {nat - 1}")
        atoms = np.asarray(self.function_atoms)
        indices = [int(n) for n in np.flatnonzero(atoms == int(atom))]
        if not indices:
            have = sorted({int(a) for a in atoms if a >= 0})
            raise ValueError(f"no Wannier function has its trial orbital on atom {atom} "
                             f"(0-based); the atoms with functions are {have}")
        cells = np.asarray(self.function_cells)
        divisions = np.asarray(self.divisions, dtype=np.int64)
        n = len(indices)
        matrix = np.zeros((n, n), dtype=self.hoppings.dtype)
        for i, m in enumerate(indices):
            for j, k in enumerate(indices):
                r = cells[m] - cells[k]
                # every residue modulo the mesh has a vector in the Wigner-Seitz set
                hit = np.flatnonzero(np.all((self.rvectors - r) % divisions == 0, axis=1))
                matrix[i, j] = self.hoppings[hit[0], m, k]
        trial = [self.trial[m] for m in indices]
        names = function_names(trial)
        angular = angular_expansion(trial)
        return OnsiteBlock(atom=int(atom), symbol=self.atom_symbols[int(atom)], spin=self.spin,
                           indices=tuple(indices), labels=names, matrix=matrix,
                           angular=angular, radial=radial_keys(trial), spinors=self.spinors)

    def same_functions_as(self, other) -> bool:
        """``True`` when ``other`` holds the same functions in the same order, which
        is what pairs two channels of ``nspin = 2`` like with like (``H_up - H_dn``).

        Compared: the number of functions, and per function the atom, the cell,
        ``l`` and ``mr``, the frame, the radial part and the site. Projection lines
        give both channels the same list; ``projections="auto"`` cuts the semicore
        shells per channel, so two channels can differ there. Refused by name, with
        the first function that differs, rather than returning ``False``.
        """
        mine, theirs = self.trial, other.trial
        if not mine or not theirs:
            raise ValueError("the functions cannot be compared: one of the sets has no trial "
                             "orbitals (SCDM)")
        if len(mine) != len(theirs):
            raise ValueError(f"the two sets hold {len(mine)} and {len(theirs)} functions")
        from defuqumat.wannier.onsite import function_names, radial_keys

        names_a, names_b = function_names(mine), function_names(theirs)
        keys_a, keys_b = radial_keys(mine), radial_keys(theirs)
        for n, (p, q) in enumerate(zip(mine, theirs)):
            same = (self.function_atoms[n] == other.function_atoms[n]
                    and (p.l, p.m) == (q.l, q.m) and keys_a[n] == keys_b[n]
                    and np.allclose(p.site_frac, q.site_frac, atol=1e-8)
                    and np.allclose(p.z_axis, q.z_axis, atol=1e-8)
                    and np.allclose(p.x_axis, q.x_axis, atol=1e-8)
                    and np.array_equal(self.function_cells[n], other.function_cells[n]))
            if not same:
                raise ValueError(f"function {n} differs between the two sets: {names_a[n]} on "
                                 f"atom {self.function_atoms[n]} against {names_b[n]} on atom "
                                 f"{other.function_atoms[n]}")
        return True

    def write_hr(self, path) -> None:
        """Write ``H(R)`` as Wannier90's ``seedname_hr.dat``, in eV.

        The vectors and their degeneracies are :attr:`rvectors` and
        :attr:`degeneracy`, Wannier90's Wigner-Seitz set, and the file holds
        ``H(R)`` without the ``use_ws_distance`` images (Wannier90 writes those
        to ``seedname_wsvec.dat``, which is not written here), as Wannier90's
        own ``_hr.dat`` does. At ``nspin = 2`` it is this set's channel.
        """
        from defuqumat.wannier import files

        files.write_hr(path, self.rvectors, self.degeneracy, self.hoppings * RY_TO_EV)

    def write_w90(self, prefix, projections=(), atoms=(), extra: dict | None = None) -> None:
        """Write ``prefix.mmn``, ``.amn``, ``.eig`` and a ``.win`` for ``wannier90.x``.

        With site symmetry also ``prefix.dmn`` and ``site_symmetry = .true.``
        with its ``symmetrize_eps`` in the ``.win``. The ``.win`` carries the cell in bohr to twelve digits, the mesh in the
        order of :attr:`kpoints`, ``num_bands``, ``num_wann``, the
        ``projections`` lines and ``atoms`` (``(symbol, (f1, f2, f3))`` pairs),
        and ``extra`` keywords verbatim (the windows, ``num_iter``, ...).
        """
        from defuqumat.wannier import files

        files.write_mmn(f"{prefix}.mmn", self.mmn, self.nnlist, self.nncell)
        files.write_amn(f"{prefix}.amn", self.amn)
        files.write_eig(f"{prefix}.eig", self.eigenvalues.T * RY_TO_EV)
        lines = [f"num_bands = {self.num_bands}", f"num_wann = {self.num_wann}"]
        if self.spinors:
            # pw2wannier90.x stops on a noncollinear run without it, and
            # wannier90.x reads the projections' (u)/(d) only with it.
            lines.append("spinors = .true.")
        sym = self.site_symmetry
        if sym is not None:
            files.write_dmn(f"{prefix}.dmn", sym.ik2ir, sym.ir2ik, sym.kptsym,
                            sym.d_matrix_wann, sym.d_matrix_band)
            lines += ["site_symmetry = .true.", f"symmetrize_eps = {sym.symmetrize_eps:.1e}"]
        lines += [f"{k} = {v}" for k, v in (extra or {}).items()]
        lines += ["begin unit_cell_cart", "bohr"]
        lines += [" ".join(f"{x:.12f}" for x in row) for row in self.lattice]
        lines += ["end unit_cell_cart", "begin atoms_frac"]
        lines += [f"{sym} " + " ".join(f"{x:.12f}" for x in pos) for sym, pos in atoms]
        lines += ["end atoms_frac", "begin projections", *projections, "end projections"]
        lines += ["mp_grid = " + " ".join(str(n) for n in self.divisions), "begin kpoints"]
        lines += [" ".join(f"{x:.12f}" for x in k) for k in self.kpoints]
        lines += ["end kpoints"]
        with open(f"{prefix}.win", "w") as f:
            f.write("\n".join(lines) + "\n")


def run_wannier(
    system,
    pseudos,
    density,
    *,
    num_wann: int | None = None,
    projections="auto",
    divisions=None,
    num_bands: int | None = None,
    spin: int | None = None,
    dis_win=None,
    dis_froz=None,
    exclude_bands=None,
    proj_min: float = 0.01,
    proj_max: float = 0.95,
    froz_above_edge: float | None = 2.0,
    semicore="auto",
    scdm_entanglement: str = "erfc",
    scdm_mu: float | None = None,
    scdm_sigma: float | None = None,
    fermi_energy: float | None = None,
    use_ws_distance: bool = True,
    symmetry: bool | None = None,
    symmetrize_eps: float = 1.0e-8,
    engine_options: dict | None = None,
    becsum: tuple = (),
    ns=None,
    tau=None,
    field=None,
    field_scale=None,
    conv_thr: float = 1.0e-10,
    k_batch="default",
    calculation=None,
    keep_states: bool = False,
    nbnd_buffer: int | str | None = None,
) -> WannierFunctions:
    """Maximally localized Wannier functions of ``num_bands`` bands.

    Args:
        num_wann: the number of Wannier functions. With ``projections="auto"``
            it is the number of pseudo-atomic orbitals left after the semicore
            cut, and another value is refused.
        projections: ``"auto"`` (projectability disentanglement on the
            pseudo-atomic orbitals, :mod:`defuqumat.wannier.pao`), ``"scdm"``
            (the selected columns of the density matrix,
            :mod:`defuqumat.wannier.scdm`; never with symmetry), or Wannier90
            projection lines, as a list of strings (``"Si:sp3"``,
            ``"f=0,0,0.5:s"``, ``"C:l=1,mr=1:z=0,0,1"``); the first
            ``num_wann`` orbitals they define are the trial orbitals. A
            ``c=x,y,z`` site is cartesian in angstrom, as in a ``.win`` file;
            a first line ``ang`` or ``bohr`` is refused. On spinor states the
            lines are read as with Wannier90's ``spinors = .true.``: each
            orbital up then down along ``z``, ``"Pt:d(u)"`` for one of them,
            and a quantisation axis ``[0,0,1]`` or ``[0,0,-1]`` only.
        divisions: the uniform Gamma-centred mesh ``(n1, n2, n3)``; defaults to
            the grid the k-points came from.
        num_bands: the bands taken in after ``exclude_bands``, Wannier90's
            meaning; defaults to ``num_wann`` for given projections (no
            disentanglement) and, for ``"auto"``, to twice the number of
            pseudo-atomic orbitals less the cut semicore bands.
        spin: at ``nspin = 2``, the channel, 0 or 1.
        dis_win, dis_froz: ``(min, max)`` of the outer and the frozen window in
            eV; Wannier90's ``dis_win_min/max`` and ``dis_froz_min/max``. Either
            end of ``dis_win`` may be ``None`` for open, and only the lower end
            of ``dis_froz``, as in Wannier90. Not with ``"auto"``.
        exclude_bands: Wannier90's ``exclude_bands``, 1-based indices of the
            solved bands left out of everything. With ``"auto"`` it is set by
            the semicore cut and cannot be given.
        proj_min, proj_max: ``"auto"``: a multiplet whose mean projectability
            is below ``proj_min`` is dropped, at or above ``proj_max`` frozen.
        froz_above_edge: ``"auto"``: every multiplet up to this many eV above
            the edge (``fermi_energy`` for a metal, the conduction band minimum
            of an insulator) is frozen too; ``None`` for projectability alone.
        semicore: ``"auto"`` cuts the semicore shells whose bands lie below the
            valence with a gap, ``True`` cuts them whenever their bands can be
            named, ``False`` keeps them.
        scdm_entanglement, scdm_mu, scdm_sigma: ``projections="scdm"``
            (:mod:`defuqumat.wannier.scdm`): ``pw2wannier90``'s keywords, the
            weight ``f(e)`` of the column selection, ``"isolated"`` (1),
            ``"erfc"`` or ``"gaussian"``, with ``mu`` and ``sigma`` in eV. With
            neither given (``erfc`` or ``gaussian``), they come from the erfc
            fit of the projectability onto the pseudo-atomic orbitals, ``mu =
            mu_fit - 3 sigma_fit``, ``sigma = sigma_fit`` (Vitale et al.), and
            ``num_wann`` defaults to the number of orbitals; ``"isolated"``
            defaults ``num_wann`` to the occupied bands of an insulator. Without
            ``dis_win`` and ``dis_froz`` the subspace is the Loewdin projection
            of the SCDM ``A`` (``dis_num_iter = 0``, Vitale's SCDM+MLWF); with
            either, the disentanglement runs in those windows as for given
            projections.
        fermi_energy: the Fermi level in Ry of a smeared ground state, which
            makes the run a metal for the edge; ``None`` for an insulator.
        use_ws_distance: Wannier90's ``use_ws_distance`` (its default) for the
            interpolation.
        symmetry: impose the space group of the run on the Wannier functions
            (Wannier90's ``site_symmetry``): ``U(gk) = d(g,k) U(k) D(g,k)^+``
            for every operation the SCF used. Needs a band set, an outer
            window and a frozen window that cut no degenerate multiplet; with
            ``"auto"`` the selection keeps whole multiplets and whole stars.
            ``None`` (the default) imposes it when the input allows it and
            otherwise runs without it, with a warning naming the reason
            (``.symmetry_fallback``); ``True`` gives an error instead;
            ``False`` turns it off.
        symmetrize_eps: Wannier90's ``symmetrize_eps``, the tolerance of the
            little-group average at each irreducible k (its default is 1e-3;
            1e-8 here, so that the symmetry holds to that order).
        engine_options: any other field of
            :class:`~defuqumat.wannier.engine.EngineOptions`, in Wannier90's
            units (``num_iter``, ``conv_tol`` in A^2, ``conv_window``,
            ``dis_num_iter``, ``dis_mix_ratio``, ``guiding_centres``, ...).
        becsum, ns, tau, field, field_scale: the converged state that cannot be
            rebuilt from the density.
        conv_thr: the fixed-density solve's threshold.
        keep_states: keep the solved states on the result (``.states``), for an
            overlap with another set; off by default, since they are the largest
            array of the run.
        nbnd_buffer: buffer bands solved above the ``nsolve + 4`` bands of the
            source and dropped (:class:`~defuqumat.workflows.topology.DFTSource`);
            ``None`` takes ``DEFUQUMAT_NBND_BUFFER``, else 0.
    """
    from defuqumat.system.symmetry import require_no_spin_flip
    require_no_spin_flip(system, "run_wannier")
    from defuqumat.solvers.davidson import resolve_degeneracy_tol
    from defuqumat.wannier.engine import EngineOptions, absolute_u_opt, kmesh_get, run_engine
    from defuqumat.wannier.interpolation import wannier_hamiltonian, ws_distance_shifts
    from defuqumat.wannier.matrices import overlap_matrices, projection_matrices
    from defuqumat.wannier.projections import apply_projection_selection, parse_projections
    from defuqumat.wannier.sitesym import SiteSymmetryError
    from defuqumat.workflows.topology import _occupied_bands, _source

    if getattr(system, "spiral", False):
        raise NotImplementedError(
            "Wannier functions of a spin spiral are not implemented: the two spinor "
            "components live on the spheres of k + q/2 and k - q/2, and the overlaps "
            "M between neighbouring k-points were never built for that pair of spheres")
    spinors = system.npol == 2
    if spinors and isinstance(projections, str):
        raise NotImplementedError(
            f"projections = {projections!r} on spinor states is not implemented: the "
            "pseudo-atomic and SCDM trial functions were built and checked for scalar "
            "states only; give the projection lines (Wannier90's spinors = .true. "
            "syntax, \"Pt:d\" for both spins or \"Pt:d(u)\" for one)")
    if getattr(system.kpoints, "gamma_only", False):
        raise NotImplementedError(
            "Wannier functions of a K_POINTS gamma run are not implemented: the "
            "engine's gamma-point branch (dis_extract_gamma, overlap_project_gamma) "
            "is not ported; run with a k-point grid")
    if system.nspin == 2 and spin not in (0, 1):
        raise ValueError("at nspin = 2 the channel is wannierised alone: pass spin = 0 or 1")
    if system.nspin != 2 and spin is not None:
        raise ValueError("spin is only for nspin = 2")
    from defuqumat.pseudo.average import datasets_for_run
    # The datasets the states are computed with (``average_pp``), since the
    # PAO trial orbitals are built from the same ones.
    pseudos = datasets_for_run(system, pseudos)
    scdm = isinstance(projections, str) and projections == "scdm"
    if symmetry not in (None, True, False):
        raise ValueError(f"symmetry must be None, True or False, not {symmetry!r}")
    if symmetry is not None:
        symmetry = bool(symmetry)  # 0, 1 and numpy's booleans pass the test above
    obstacle = None
    if symmetry is not False:
        obstacle = _symmetry_obstacle(system, projections, scdm, exclude_bands, engine_options)
        if obstacle is not None and symmetry is True:
            raise NotImplementedError(obstacle)
    if divisions is None:
        divisions = system.kpoints.grid
    if divisions is None:
        raise ValueError("Wannier functions need a uniform mesh: pass divisions=(n1, n2, n3)")
    divisions = tuple(int(n) for n in divisions)
    auto = isinstance(projections, str) and not scdm
    if auto and projections != "auto":
        raise ValueError(f"projections must be 'auto', 'scdm' or a list of Wannier90 lines, "
                         f"not {projections!r}")
    if auto and (dis_win is not None or dis_froz is not None):
        raise ValueError("projections='auto' chooses the outer and frozen sets itself; "
                         "dis_win and dis_froz are for given projections")
    if auto and exclude_bands is not None:
        raise ValueError("projections='auto' sets exclude_bands by the semicore cut; "
                         "give the projections to exclude bands by hand")
    if auto and any(k in (engine_options or {}) for k in
                    ("dis_win_min", "dis_win_max", "dis_froz_min", "dis_froz_max")):
        raise ValueError("projections='auto' chooses the outer and frozen sets itself; "
                         "the windows in engine_options would not be read")
    if not auto:
        # before the band solve, which is the expensive part
        from types import SimpleNamespace

        from defuqumat.wannier.engine import _check_windows

        given = dict(engine_options or {})
        win = (None, None) if dis_win is None else tuple(dis_win)
        froz = (None, None) if dis_froz is None else tuple(dis_froz)
        _check_windows(SimpleNamespace(
            dis_win_min=given.get("dis_win_min", win[0]),
            dis_win_max=given.get("dis_win_max", win[1]),
            dis_froz_min=given.get("dis_froz_min", froz[0]),
            dis_froz_max=given.get("dis_froz_max", froz[1])))

    points = uniform_mesh(divisions)
    at = np.asarray(system.cell.at, dtype=float)
    bg = np.asarray(system.cell.bg, dtype=float)
    volume = float(system.cell.volume)
    crystal = np.asarray(system.structure.positions_crystal(system.cell), dtype=float)
    symbols = list(system.structure.symbols)

    if auto:
        from defuqumat.wannier import pao as paomod

        paos = paomod.pao_projections(pseudos, system.structure, crystal)
        candidates = [i for i, p in enumerate(paos)
                      if p.orbital in paomod.semicore_candidates(pseudos[p.species])]
        n_full = len(paos)
        nsolve = (2 * n_full if num_bands is None
                  else int(num_bands) + (len(candidates) if semicore is not False else 0))
        excluded = ()
    elif scdm:
        from defuqumat.wannier import pao as paomod
        from defuqumat.wannier import scdm as scdmmod

        scdmmod.check_parameters(scdm_entanglement, scdm_mu, scdm_sigma)
        isolated = scdm_entanglement == "isolated"
        need_pao = not isolated and (scdm_mu is None or num_wann is None)
        paos = paomod.pao_projections(pseudos, system.structure, crystal) if need_pao else None
        if num_wann is None:
            if isolated:
                if fermi_energy is not None:
                    raise ValueError("scdm_entanglement = 'isolated' needs num_wann for a metal: "
                                     "it has no occupied band count")
                num_wann = _occupied_bands(system, pseudos, density, spin)
            else:
                num_wann = len(paos)
        num_wann = int(num_wann)
        if num_bands is None:
            num_bands = num_wann if isolated else 2 * (len(paos) if need_pao else num_wann)
        num_bands = int(num_bands)
        if num_bands < num_wann:
            raise ValueError(f"num_bands = {num_bands} is fewer than num_wann = {num_wann}")
        excluded = tuple(sorted({int(b) for b in (exclude_bands or ())}))
        nsolve = num_bands + len(excluded)
        if excluded and (excluded[0] < 1 or excluded[-1] > nsolve):
            raise ValueError(f"exclude_bands must lie in 1..{nsolve} (num_bands plus the "
                             "excluded ones)")
    else:
        if num_wann is None:
            raise ValueError("num_wann is needed with given projections")
        # The reciprocal lattice in 1/A, Wannier90's unit: a ``c=`` site is in
        # angstrom in a ``.win`` file, and so in the ``.win`` that ``write_w90``
        # writes (audit 2026-11-20c #5; it was read in bohr before).
        parsed = parse_projections(list(projections), symbols, crystal.T,
                                   bg / BOHR_TO_ANGSTROM, spinors=spinors)
        trial = apply_projection_selection(parsed, num_wann, None)
        if spinors:
            from defuqumat.wannier.matrices import check_spin_axes
            check_spin_axes(trial)  # before the band solve
        num_bands = int(num_wann if num_bands is None else num_bands)
        if num_bands < num_wann:
            raise ValueError(f"num_bands = {num_bands} is fewer than num_wann = {num_wann}")
        excluded = tuple(sorted({int(b) for b in (exclude_bands or ())}))
        nsolve = num_bands + len(excluded)
        if excluded and (excluded[0] < 1 or excluded[-1] > nsolve):
            raise ValueError(f"exclude_bands must lie in 1..{nsolve} (num_bands plus the "
                             "excluded ones)")

    # symmetry=None: a reason the input shows is decided here, after every argument
    # check and before any state is solved, so an invalid call errs without a warning.
    fallback = None
    impose = symmetry is not False
    if obstacle is not None:
        impose, fallback = False, _warn_fallback(obstacle)

    # The engine's reciprocal lattice in 1/A: its tolerances are Wannier90's.
    kmesh = kmesh_get(points.T, bg / BOHR_TO_ANGSTROM)

    source = _source(system, pseudos, density, nsolve, nsolve + 4, conv_thr, k_batch,
                     becsum=becsum, ns=ns, field=field, field_scale=field_scale,
                     calculation=calculation, spin=spin, tau=tau,
                     nbnd_buffer=nbnd_buffer)
    # The gap test guards a topological invariant; a disentangled set is
    # entangled with the bands above it by construction.
    source = dataclasses.replace(source, gap_tol=0.0)
    states = source.states(points, keep_projectors=True)
    kept_states = states if keep_states else None
    all_energies = np.asarray(states.energies, dtype=float)  # (nk, nsolve + 4) Ry
    k_batch_m = None if k_batch == "default" else k_batch

    extra = {}
    outer = frozen = None
    sym, nsym = None, 1
    if auto:
        tol_ev = resolve_degeneracy_tol(PAO_DEGENERACY_TOL, states.ethr) * RY_TO_EV
        energies_ev = all_energies[:, :nsolve] * RY_TO_EV
        amn_raw, overlap = paomod.pao_matrices(states, paos, pseudos, nsolve, volume)
        mmn_all = overlap_matrices(states, kmesh, nsolve, k_batch=k_batch_m)
        ortho_all, _ = paomod.orthonormal_projections(amn_raw, overlap)
        n_cut, semicore_note = paomod.semicore_cut(energies_ev, ortho_all, candidates, tol_ev,
                                                   mode=semicore)
        cut = set(candidates) if n_cut else set()
        if system.nspin == 2 and candidates and semicore == "auto":
            # semicore="auto" decides on this channel's bands alone (and True can
            # refuse), so the other channel may keep another set of orbitals.
            warnings.warn(
                f"projections='auto' at nspin = 2: the semicore cut ({semicore_note}) was "
                f"decided on the bands of channel {spin} alone, so the other channel may keep a "
                "different set of orbitals; check the two with WannierFunctions."
                "same_functions_as, or pass semicore=True or False to fix the choice",
                stacklevel=3)
        keep_orbitals = [i for i in range(n_full) if i not in cut]
        n_kept = len(keep_orbitals)
        if num_wann is None:
            num_wann = n_kept
        elif int(num_wann) != n_kept:
            raise ValueError(f"projections='auto' makes {n_kept} functions, one per "
                             f"pseudo-atomic orbital kept; num_wann = {num_wann} was asked")
        num_wann = int(num_wann)
        num_bands = (nsolve - n_cut) if num_bands is None else int(num_bands)
        if n_cut + num_bands > nsolve:
            raise ValueError(f"num_bands = {num_bands} with {n_cut} excluded needs more than "
                             f"the {nsolve} bands solved")
        bands = np.arange(n_cut, n_cut + num_bands)
        excluded = tuple(range(1, n_cut + 1))
        amn_ortho, p_all = paomod.orthonormal_projections(amn_raw, overlap, keep_orbitals)
        amn = amn_ortho[bands]
        projectability = p_all[:, bands]
        energies = all_energies[:, bands]
        if fermi_energy is not None:
            edge = float(fermi_energy)
        else:
            nocc = _occupied_bands(system, pseudos, density, spin)
            if nocc >= all_energies.shape[1]:
                raise ValueError("the conduction band minimum needs more bands than were solved")
            edge = float(all_energies[:, nocc].min())
        froz_max = None if froz_above_edge is None else edge * RY_TO_EV + float(froz_above_edge)
        averaged = paomod.block_average(projectability, energies * RY_TO_EV, tol_ev)
        top = n_cut + num_bands
        above = all_energies[:, top] * RY_TO_EV if top < all_energies.shape[1] else None
        trial = [paos[i] for i in keep_orbitals]
        if impose:  # P164b: the representations first, so the selection keeps the stars
            try:
                sym, nsym = _symmetry_data(system, states, trial, num_bands, points,
                                           symmetrize_eps, bands=bands)
            except SiteSymmetryError as exc:
                if symmetry is True:
                    raise
                fallback = _warn_fallback(str(exc))
        del states

        def select(sym):
            return paomod.select_states(
                energies * RY_TO_EV, averaged, num_wann=num_wann, proj_min=proj_min,
                proj_max=proj_max, froz_max=froz_max, tol=tol_ev, energy_above=above,
                kpoints=points, sym=sym)

        try:
            outer, frozen = select(sym)
        except SiteSymmetryError as exc:
            if symmetry is True or sym is None:
                raise
            fallback = _warn_fallback(str(exc))
            sym, nsym = None, 1
            outer, frozen = select(None)
        mmn = mmn_all[np.ix_(bands, bands)]
        labels = tuple(f"{symbols[p.atom]}{p.atom + 1} {p.name}" for p in trial)
        extra = dict(projectability=averaged, edge=edge, projection_labels=labels,
                     semicore=semicore_note,
                     projection_lines=tuple(p.w90_line() for p in trial))
    elif scdm:
        keep = np.array([b for b in range(nsolve) if b + 1 not in set(excluded)])
        energies = all_energies[:, keep]
        energies_ev = energies * RY_TO_EV
        if excluded:
            mmn = overlap_matrices(states, kmesh, nsolve, k_batch=k_batch_m)[np.ix_(keep, keep)]
        else:
            mmn = overlap_matrices(states, kmesh, num_bands, k_batch=k_batch_m)
        mu, sigma, mu_fit, sigma_fit = scdm_mu, scdm_sigma, None, None
        if need_pao:
            tol_ev = resolve_degeneracy_tol(PAO_DEGENERACY_TOL, states.ethr) * RY_TO_EV
            amn_raw, overlap = paomod.pao_matrices(states, paos, pseudos, nsolve, volume)
            _, p_all = paomod.orthonormal_projections(amn_raw, overlap)
            extra["projectability"] = paomod.block_average(p_all[:, keep], energies_ev, tol_ev)
            if mu is None:
                mu_fit, sigma_fit = scdmmod.fit_erfc(energies_ev, extra["projectability"])
                mu, sigma = mu_fit - scdmmod.KAPPA * sigma_fit, sigma_fit
        amn, choice = scdmmod.scdm_projections(
            states, keep, energies_ev, num_wann, entanglement=scdm_entanglement, mu=mu,
            sigma=sigma, k_batch=k_batch_m, mu_fit=mu_fit, sigma_fit=sigma_fit)
        del states
        if choice.singular_min < 1.0e-8:
            import warnings
            warnings.warn(f"the SCDM projections are nearly rank deficient at some k-point "
                          f"(smallest singular value {choice.singular_min:.2e} of the largest); "
                          "mu is too low for num_wann", stacklevel=2)
        trial = [_Site(p) for p in choice.points]
        extra.update(scdm=choice, projection_labels=tuple(
            "SCDM r=(" + ", ".join(f"{x:.4f}" for x in p) + ")" for p in choice.points))
    else:
        keep = np.array([b for b in range(nsolve) if b + 1 not in set(excluded)])
        energies = all_energies[:, keep]
        if excluded:
            mmn = overlap_matrices(states, kmesh, nsolve, k_batch=k_batch_m)[np.ix_(keep, keep)]
            amn = projection_matrices(states, trial, nsolve, volume)[keep]
        else:
            mmn = overlap_matrices(states, kmesh, num_bands, k_batch=k_batch_m)
            amn = projection_matrices(states, trial, num_bands, volume)
        if impose:
            try:
                sym, nsym = _symmetry_data(system, states, trial, num_bands, points,
                                           symmetrize_eps)
            except SiteSymmetryError as exc:
                if symmetry is True:
                    raise
                fallback = _warn_fallback(str(exc))
        del states

    window = dict(engine_options or {})
    if dis_win is not None:
        window["dis_win_min"], window["dis_win_max"] = dis_win
    if dis_froz is not None:
        window["dis_froz_min"], window["dis_froz_max"] = dis_froz
    if scdm and dis_win is None and dis_froz is None:
        # Vitale et al.: SCDM in place of the SMV disentanglement, the subspace
        # the Loewdin projection of A (no window, no iteration), then the spread.
        window.setdefault("dis_num_iter", 0)
    options = EngineOptions(**window)
    site_cart = np.array([p.site_frac for p in trial]) @ at * BOHR_TO_ANGSTROM
    if not options.guiding_centres:
        _warn_far_sites(site_cart, kmesh.bk[:, :, 0].T, trial)

    def engine(sym, outer, frozen):
        return run_engine(mmn, amn, energies.T * RY_TO_EV, kmesh, num_wann, options,
                          kpt_frac=points.T, real_lattice=at * BOHR_TO_ANGSTROM,
                          mp_grid=divisions, site_cart=site_cart, outer=outer, frozen=frozen,
                          sym=sym)

    try:
        result = engine(sym, outer, frozen)
    except SiteSymmetryError as exc:
        # The symmetric engine refused (a cut multiplet, a frozen irrep the trial
        # orbitals lack, a set that differs along a star): the free run on the
        # same matrices, with the free selection of the automatic set.
        if symmetry is True or sym is None:
            raise
        fallback = _warn_fallback(str(exc))
        sym, nsym = None, 1
        if auto:
            outer, frozen = select(None)
        result = engine(None, outer, frozen)
    if auto:
        extra.update(outer=outer.T.copy(), frozen=frozen.T.copy())

    rank, rank_point = _projection_rank(amn, result.lwindow, num_wann)
    v = np.einsum("bwk,wnk->kbn", absolute_u_opt(result), result.u_matrix)  # (nk, nb, nw)
    irvec, ndegen, hr = wannier_hamiltonian(v, energies, points, divisions, at)
    a2 = BOHR_TO_ANGSTROM ** 2
    centres = result.centres / BOHR_TO_ANGSTROM
    shifts = ws_distance_shifts(irvec, centres, divisions, at) if use_ws_distance else None
    terms = result.terms
    return WannierFunctions(
        num_wann=num_wann, num_bands=num_bands, centres=centres,
        spreads=result.spreads / a2, omega_i=terms.om_i / a2, omega_d=terms.om_d / a2,
        omega_od=terms.om_od / a2, kpoints=points, divisions=divisions,
        eigenvalues=energies, u_matrix=v, rvectors=irvec, degeneracy=ndegen, hoppings=hr,
        lattice=at, disentangled=result.disentangled,
        converged=result.converged and result.dis_converged, iterations=result.iterations,
        spin=spin, mmn=mmn, amn=amn, nnlist=kmesh.nnlist, nncell=kmesh.nncell,
        ws_shifts=shifts, excluded_bands=excluded, solved_bands=nsolve, site_symmetry=sym,
        nsym=nsym, symmetry_fallback=fallback, spinors=spinors,
        trial=() if scdm else tuple(trial), atom_symbols=tuple(symbols), states=kept_states,
        projection_rank=rank, projection_rank_point=rank_point,
        **_function_sites(() if scdm else trial, crystal, num_wann), **extra)


def _projection_rank(amn, lwindow, num_wann) -> tuple:
    """``(min_k s_min/s_max, k)`` of ``A(k)`` on the rows of the outer window; 0 at a point
    whose window holds fewer bands than functions."""
    amn = np.asarray(amn)
    worst, point = np.inf, -1
    for k in range(amn.shape[2]):
        rows = np.flatnonzero(np.asarray(lwindow)[:, k])
        if rows.size < num_wann:
            ratio = 0.0
        else:
            s = np.linalg.svd(amn[rows, :num_wann, k], compute_uv=False)
            ratio = float(s.min() / s.max()) if s.max() > 0 else 0.0
        if ratio < worst:
            worst, point = ratio, k
    return float(worst), int(point)


def _function_sites(trial, crystal: np.ndarray, num_wann: int) -> dict:
    """The atom of each function's trial site, and the lattice vector to it."""
    atoms = np.full(num_wann, -1, dtype=np.int64)
    cells = np.zeros((num_wann, 3), dtype=np.int64)
    for n, p in enumerate(trial):
        site = np.asarray(p.site_frac, dtype=float)
        candidates = [int(p.atom)] if hasattr(p, "atom") else range(len(crystal))
        for a in candidates:
            d = site - crystal[a]
            if np.abs(d - np.rint(d)).max() < 1.0e-5:
                atoms[n], cells[n] = a, np.rint(d).astype(np.int64)
                break
    return dict(function_atoms=tuple(int(a) for a in atoms), function_cells=cells)


def _symmetry_data(system, states, trial, num_bands, points, symmetrize_eps, bands=None):
    """``(sym, nsym)`` of the run's group; ``sym`` is ``None`` for the identity alone,
    which is then a no-op bit for bit (not routed through the symmetric engine)."""
    from defuqumat.wannier.dmatrix import operations_of, site_symmetry_data

    operations = operations_of(system.cell, system.symmetry_group(nosym=system.nosym))
    if operations.nsym == 1:
        return None, 1
    return site_symmetry_data(states, trial, num_bands, operations, points,
                              symmetrize_eps=symmetrize_eps, bands=bands), operations.nsym


@dataclass(frozen=True)
class _Site:
    """A selected grid point, as the site of a function (``guiding_centres``)."""

    site_frac: np.ndarray


def _refuse_for_symmetry(system, projections, dis_froz, engine_options) -> None:
    """What ``symmetry=True`` does not treat, refused before any state is solved.

    ``dis_froz`` is accepted since P164b; the argument stays for the callers."""
    obstacle = _input_obstacle(system, projections, engine_options)
    if obstacle is not None:
        raise NotImplementedError(obstacle)


def _input_obstacle(system, projections, engine_options) -> str | None:
    """The first reason the site symmetry cannot be imposed that the input shows,
    or ``None``: spinor states, a string projection other than ``"auto"``,
    ``precond``, a magnetic group."""
    if getattr(system, "npol", 1) == 2:
        # A nonmagnetic spinor run has an ordinary (not magnetic) group, so
        # without this the symmetric route would be taken and stop in
        # dmatrix.py on the band representation, an error the fallback of
        # symmetry=None does not catch.
        return ("symmetry for spinor states is not implemented: a spinor Wannier "
                "function transforms under the double group, with the spin rotated "
                "with the orbital and time reversal pairing the two spins, and the site "
                "symmetry here carries neither")
    if isinstance(projections, str) and projections != "auto":
        return (f"projections = {projections!r} together with symmetry is not implemented: "
                "the site symmetry needs trial orbitals that form a representation of the "
                "group, given as projection lines or as 'auto'")
    if (engine_options or {}).get("precond"):
        return "precond together with symmetry was not validated"
    group = system.symmetry_group(nosym=system.nosym)
    if group.magnetic:
        return ("symmetry with a magnetic group is not implemented: some operations of this "
                "run are symmetries only with time reversal (a spin flip), which the unitary "
                "site symmetry does not carry")
    return None


def _symmetry_obstacle(system, projections, scdm, exclude_bands, engine_options) -> str | None:
    """The pre-solve refusals of the site symmetry, in the order ``symmetry=True``
    has raised them since P165: SCDM, then :func:`_input_obstacle`, then
    ``exclude_bands`` given by hand."""
    if scdm:
        return ("projections = 'scdm' together with symmetry is not implemented: the columns "
                "the QR factorisation selects at Gamma do not transform with the group, so "
                "the trial functions are not a representation of it")
    obstacle = _input_obstacle(system, projections, engine_options)
    if obstacle is not None:
        return obstacle
    if exclude_bands:
        return "exclude_bands together with symmetry was not validated"
    return None


def _warn_far_sites(site_cart: np.ndarray, b: np.ndarray, trial) -> None:
    """Warn when a trial site is so far from the origin that ``|b . tau| >= pi`` for a
    neighbour vector ``b`` of the mesh.

    Wannier90's centre is ``-(1/N_k) sum w_b b Im ln M_nn(k, b)``, and ``Im ln``
    takes its branch in ``(-pi, pi]``. A function centred where ``b . tau``
    passes ``pi`` is put at the wrong image, with a spread that is too large and
    an ``Omega_D`` that is not small, and that reaches ``use_ws_distance``, the
    interpolation and any minimisation (measured on FeO: one O p set at 24.4
    against 0.89 A^2, and wannier90.x prints the same on the same matrices). The
    hoppings of a projection-only set do not depend on it. Both units are angstrom.
    """
    phase = np.abs(site_cart @ b.T).max(axis=1)            # (nw,)
    far = np.flatnonzero(phase >= np.pi * (1.0 - 1e-9))
    if not len(far):
        return
    sites = sorted({tuple(round(float(x), 6) for x in trial[n].site_frac) for n in far})
    warnings.warn(
        f"{len(far)} trial orbitals sit far from the origin (sites {sites} in crystal "
        f"coordinates, |b . tau| up to {phase.max() / np.pi:.2f} pi for a neighbour b of the "
        "mesh), so Wannier90's spread formula puts their centres at the wrong image: the "
        "centres, the spreads, use_ws_distance and any minimisation are wrong. Pass "
        "engine_options=dict(guiding_centres=True), or give each site at the lattice image of "
        "its atom nearest the origin", stacklevel=3)


def _warn_fallback(reason: str) -> str:
    """``symmetry=None``'s warning: the run goes on without site symmetry."""
    warnings.warn(f"the Wannier functions are computed without the site symmetry of the "
                  f"crystal, because: {reason}. Pass symmetry=False to run without it "
                  "silently, or symmetry=True to make this an error", stacklevel=3)
    return reason
