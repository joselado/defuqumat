# Stage 2: holding an orbital order in a collinear run, the design (2026-11-30)

This note fixes the functional, its derivative, what a run reports, the symmetry rule, the
refusals, the call and the checks of Stage 2 of `plans/spin-orbital-model.md`, before any
code is written. Each point was read in the source of the worktree (branch
`spin-orbital-constraint`, which holds Stage 1) and then computed where a number could
decide it. No SCF of the plane-wave code was run. The names are functions, so `grep` them
before relying on a line number. Where this note disagrees with the plan, this note wins,
and the differences are listed in "What changes in the plan".

| point | verdict |
|---|---|
| 1. the functional | $F = E + \sum_c \tfrac{\lambda_c}{2}(w_c - t_c)^2$ with $w_c$ linear in the packed `ns`. The direction of $\boldsymbol\tau$ is one row with target 0. Its gradient is $\lambda_c (w_c - t_c)\,\Gamma_c$, real and symmetric, with no factor of 2 |
| 2. what is reported | the total needs no new line: one `v_ns` carries the penalty and `deband` removes it. The slope is a vector in the $(\tau^z, \tau^x)$ plane, $-\lambda\,\tau_\perp\,\hat{\mathbf e}_\perp$. The plan's $-\lambda\tau_\perp\tau_\parallel$ is its angular part at a fixed length, and the radial part is not zero |
| 3. symmetry | nothing symmetrizes a `v_ns` today, and nothing should. The guard is on the target direction (an angle modulo $2\pi$). A guard on the penalty alone (modulo $\pi$) lets a group through that averages $\boldsymbol\tau$ to zero |
| 4. refusals | seven by name, two of them not in the plan: `mixing_mode = 'robust'` and the real-time propagation, both open today for the spinor `TENSOR_MOMENTS` too |
| 5. the call | a derived calculator, `Calculator.with_orbital_constraint`, with the constraint on `System.hubbard`. A `get_scf` option would bypass the refusal of the forces |
| 6. checks | the finite difference is taken in the $\tau$ plane with measured $\boldsymbol\tau$, between states of one sheet. FeO has two states for one $\boldsymbol\tau$, so the sheet is seeded and reported |

## How the checks were run

The scripts are in `design_checks/`, with their logs beside them. Each is run from the
worktree root as
`PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage2/design_checks/<script>` and
prints `defuqumat.__file__` first.

- `check1_functional_feo.py` (`check1.log`): FeO of the guide from
  `build_system(parse_pw_input(...))`, `OrbitalBasis.build` with the cubic reference, the
  occupation matrices of the Stage 1.0 record (`stage1/four_k2_{b,c,d}.npz`), `jax.grad` of
  the penalty, the operations that keep a target, the two sheets of FeO and the seed rule
  of point 6.
- `check2_model_scf.py` (`check2.log`): a model SCF with the layout of the code (one $d$
  shell, four bath orbitals, two spin channels, six k-points in pairs $\pm k$, Dudarev
  $U = 0.3$ Ry). The Hubbard energy and potential are checked against the package once
  (2e-16, 9e-16), and the total is assembled as `run_scf` assembles it.
- `check3_card_labels.py` (`check3.log`): every label of `moment_matrices(l)` for $l = 2$
  and $l = 1$, sorted by what a collinear run can hold.

## 1. The functional

**The indices first.** In a collinear run `ns` is `(2, nslot, ldmx, ldmx)`, real, with
`ns[s, slot, a, c]` $= \mathrm{Re}\,\rho^s_{ca}$ (CONVENTIONS.md (i)). Channel 0 is up and
channel 1 is down. `slot` is the position of the atom in `setup.atoms`. For FeO of the
guide the atoms are Fe1 = atom 2 = slot 0 and Fe2 = atom 3 = slot 1.

**Which channel.** The pseudospin of a $d^6$ ion is read in the minority channel along the
atom's own axis, as `orbital_order` reads it. In a collinear run the axis is $\pm z$, so
the minority channel is one index of the leading axis, and it differs from atom to atom.
Measured on the record (`check1.log` B):

| atom | slot | $\mathrm{Tr}\,$`ns[0]`, $\mathrm{Tr}\,$`ns[1]` in state (c) | minority channel |
|---|---|---|---|
| Fe1, majority up | 0 | 4.992, 1.771 | `ns[1, 0]` |
| Fe2, majority down | 1 | 1.771, 4.992 | `ns[0, 1]` |

So for an atom whose majority is down, the constrained block is `ns[0, slot]`.
`ns_channel_blocks` decides the channel from the trace of the measured matrix. A penalty
cannot do that, since the choice would branch on a traced value. The channel is therefore
resolved once, when the constraint is built, from `calculation.starting_ns()` with the same
rule as `seed_occupations` (the larger trace is the majority, a tie is refused by name),
and it is stored as a plain index. The result says when the converged trace disagrees.

**The pseudospin as two linear forms.** With `B = basis.doublet_vectors(atom, doublet)`,
columns $a$ and $b$ on the code's harmonics,

$$
\Gamma_z = a\,a^T - b\,b^T, \qquad \Gamma_x = a\,b^T + b\,a^T, \qquad
\tau^z = \sum_{ac}\Gamma_z[a,c]\;\texttt{ns}[s,\text{slot},a,c], \qquad
\tau^x = \sum_{ac}\Gamma_x[a,c]\;\texttt{ns}[s,\text{slot},a,c],
$$

meaning that $\tau^z = N_{00} - N_{11}$ and $\tau^x = N_{01} + N_{10}$ with
$N = B^T n B$, which is S6 for a symmetric block. On the record, state (c) gives
$(\tau^z, \tau^x) = (+0.7057, 0.0000)$ on both atoms from these forms and from
`orbital_order` alike, and state (d) gives $(+0.6873, 0)$. The angle is
$\theta = \mathrm{atan2}(\tau^x, \tau^z)$, as in Stage 1.

**The target direction.** For a target angle $\theta_0$,

$$
\Gamma_\parallel = \cos\theta_0\,\Gamma_z + \sin\theta_0\,\Gamma_x = v\,v^T - v_\perp v_\perp^T,
\qquad
\Gamma_\perp = -\sin\theta_0\,\Gamma_z + \cos\theta_0\,\Gamma_x = v\,v_\perp^T + v_\perp v^T,
$$

with $v = \cos\frac{\theta_0}{2}a + \sin\frac{\theta_0}{2}b$ the target orbital
(`doublet_seed(basis, atom, doublet, theta0)`) and
$v_\perp = -\sin\frac{\theta_0}{2}a + \cos\frac{\theta_0}{2}b$ its partner in the doublet.
Then $\tau_\parallel = \mathrm{Tr}(\Gamma_\parallel n) = |\tau|\cos(\theta - \theta_0)$ and
$\tau_\perp = \mathrm{Tr}(\Gamma_\perp n) = |\tau|\sin(\theta - \theta_0)$. On six seeds
built with `ns_block_from_orbitals(doublet_seed(theta))` both hold to 4e-16
(`check1.log` C). You can think of $\Gamma_\perp$ as the element between the target orbital
and its partner: it is zero when the occupied orbital of the doublet is the target one.

**The functional.** One object holds every constraint of a collinear run:

- `gamma`: `(nfix, 2, ldmx, ldmx)` real, one real symmetric $\Gamma$ per spin channel,
  padded with zeros to `ldmx`;
- `slot`: `(nfix,)` integers; `target`: `(nfix,)`; `penalty`: `(nfix,)`, in Ry.

$$
w_c = \sum_{s,a,b}\texttt{gamma}[c,s,a,b]\;\texttt{ns}[s,\texttt{slot}[c],a,b], \qquad
F = E + \sum_c \frac{\lambda_c}{2}\,(w_c - t_c)^2 .
$$

- The direction of $\boldsymbol\tau$ of one doublet is one row: `gamma[c, s_min]` $=
  \Gamma_\perp$, the other channel zero, $t_c = 0$. This is the default, and $|\tau|$ is
  free.
- Holding the length too is a second row, `gamma[c', s_min]` $= \Gamma_\parallel$ with
  $t_{c'} = \tau_0$. It is an option and never the default.
- A $p = 0$ moment of even $k$ of the `TENSOR_MOMENTS` card is one row with the same
  $\Gamma$ in both channels (point 4 says which labels pass).

No norm, no `abs` and no `atan2` enters the function that is differentiated, so the forced
zero of a symmetric state ($\boldsymbol\tau = 0$) is a regular point. In code, next to
`constraint_energy` of `defuqumat/hubbard/ftm.py`:

```python
def collinear_constraint_energy(ns, constraint):
    gamma = jnp.asarray(constraint.gamma, dtype=ns.dtype)           # (nfix, 2, ldmx, ldmx)
    blocks = ns[:, constraint.slot]                                  # (2, nfix, ldmx, ldmx)
    w = jnp.einsum("isab,siab->i", gamma, blocks)
    lam = jnp.asarray(constraint.penalty, dtype=ns.dtype)
    return 0.5 * jnp.sum(lam * (w - jnp.asarray(constraint.target, dtype=ns.dtype)) ** 2)
```

**The potential.** `hubbard_potential` (`defuqumat/hubbard/energy.py`) returns from its
collinear branch with `jax.grad(_per_channel_energy)(ns, coefficients)` and never reads
`coefficients["constraints"]`. The branch becomes

```python
potential = jax.grad(_per_channel_energy)(ns, coefficients)
constraint = coefficients.get("constraints")
if constraint is not None:
    potential = potential + jax.grad(collinear_constraint_energy)(ns, constraint)
return potential
```

and its value is

$$
V^{pen}[s, \texttt{slot}[c], a, b] = \lambda_c\,(w_c - t_c)\;\texttt{gamma}[c, s, a, b],
$$

meaning that for the direction of $\boldsymbol\tau$ it is $\lambda\,\tau_\perp\,(|v\rangle
\langle v_\perp| + |v_\perp\rangle\langle v|)$ in the minority channel of that atom and
zero everywhere else. Computed for Fe2 (slot 1, channel 0) on a random symmetric `ns`
(`check1.log` D): `jax.grad` against the formula 0.0, against its own transpose 0.0, the
other channel and the other slot 0.0, and a finite difference along a symmetric direction
$-0.33126414503$ against $\sum V\,d = -0.33126414503$.

**Why it must be symmetric, and the factor of 2.** `HubbardTerm.apply`
(`defuqumat/hubbard/operator.py`) applies $V = \sum_{ij}|\phi_i\rangle v_{ij}\langle\phi_j|$,
so a real `v_ns` gives a Hermitian operator only when it is symmetric. The collinear `ns`
is the real part of a Hermitian matrix, and $\sum_{ij} v_{ij}\,\mathrm{Re}\,n_{ij}$ equals
$\mathrm{Tr}(V\rho)$ only for a symmetric $v$, so `deband` also needs it. The trap is the
form $\tau^x = 2N_{01}$ of S6: it gives the same number on a symmetric `ns`, but its
gradient is $2\,a\,b^T$, which is not symmetric (antisymmetric part of norm 1.414). The
symmetric part of $2\,a\,b^T$ is $\Gamma_x = a\,b^T + b\,a^T$. So the rule is that the
function is written with a symmetric $\Gamma$, and then `jax.grad` over the independent
entries of the packed `ns` gives $\lambda(w - t)\Gamma$ with no extra factor: the factor of
2 of $\tau^x = 2n_{ab}$ is already the two entries $[a, b]$ and $[b, a]$ of $\Gamma_x$.
`build_constraints` asserts $\lVert\Gamma - \Gamma^T\rVert < 10^{-12}$ on every row. The
potential is not symmetrized at run time, since that would hide a wrong $\Gamma$.

**It is real.** `gamma` is real, `ns` is real in a collinear run (`occupation_matrix` ends
in `.real`), so `HubbardTerm.vns` stays real as its annotation says. `gamma` takes the
dtype of `ns`, never a literal one.

**No halving.** At `nspin = 2` `hubbard_energy` is `_per_channel_energy` with no factor, so
the penalty joins the differentiated function as it is. At `nspin = 1` the differentiated
function is the energy of one channel and the reported one is twice it, and how a penalty
enters that rule is not measured. It is refused (point 4).

## 2. What is reported

**The total energy without the penalty needs no new line.** The reading of `run_scf`
(`defuqumat/scf/driver.py`), in the order the terms are formed:

- `Calculation.hubbard_terms(ns)` returns `(eth, v_ns, terms)` with
  `eth = hubbard_energy(ns, coefficients)`, which has no penalty, and
  `v_ns = hubbard_potential(ns, coefficients)`, which will carry it.
- The Hamiltonian takes `block_potential(v_ns)`, so `eband` holds
  $\mathrm{Tr}(V^U\rho) + \mathrm{Tr}(V^{pen}\rho)$.
- `deband -= sum(ns_out * v_ns)` (the comment "`delta_e`'s `- SUM(rho%ns * v%ns)`")
  removes both, since there is one `v_ns`.
- At convergence `eth` is formed again from `ns_out`.

So `eband + deband + eth` is $\mathrm{Tr}[(T + V_{ext})P_{out}]$ plus the Hartree,
exchange-correlation and Hubbard energies at the output, which is $E$ and not $F$. This is
exactly how the spinor `TENSOR_MOMENTS` constraint is excluded today: nothing subtracts the
penalty potential by hand, the single `v_ns` does it. On the model SCF the assembled total
equals $\mathrm{Tr}(H_0 P) + E_U$ to 3.6e-15 for every constrained run (`check2.log` 2).

Three things follow, and each goes in the record of the stage.

- The unconverged total is less accurate under a penalty. The Harris term
  (`harris -= sum((ns_in - ns_out) * v_ns)`) is paired with the same `v_ns`, so the reported
  total is the Harris functional of $F$ minus the penalty at the input. Its error is first
  order in the residual, $\lambda\,\tau_\perp\,\delta\tau_\perp$, where the free run has
  second order. The checks use converged totals only.
- `mixing_mode = 'robust'` judges its trials on `_robust_merit`, which is $E$ at the
  output. Under a penalty on `ns` the fixed point is of $F$, and the merit has no penalty
  term. This is open today for the spinor constraint. It is refused (point 4).
- Nothing reports the penalty of `TENSOR_MOMENTS` today. `SCFResult.constraint_energy` is
  the magnetic one, and the sentence "carried separately" in `ftm.py` has no code behind
  it. The test calls `measured_moments` by hand.

**The slope.** Let $\bar E(\boldsymbol\tau)$ be the energy minimized over everything except
the two components of $\boldsymbol\tau$ of the held doublet. A converged constrained state
is stationary for $F$, so for any first-order change of the state
$\delta E = -\lambda\,\tau_\perp\,\delta\tau_\perp$, and

$$
\frac{\partial\bar E}{\partial\boldsymbol\tau} = \mathbf g = -\lambda\,\tau_\perp\,\hat{\mathbf e}_\perp(\theta_0),
\qquad \hat{\mathbf e}_\perp = (-\sin\theta_0, \cos\theta_0) \text{ in } (\tau^z, \tau^x),
$$

with one such vector per held atom. With a smearing, $E$ here is the total with its
smearing term, the one that is stationary and the one `total_energy` is; FeO is an
insulator in every state of the record but the shared one, so nothing changes there. In
polar coordinates of the plane,
$\tau_\parallel = |\tau|\cos(\theta - \theta_0)$ and $\tau_\perp = |\tau|\sin(\theta - \theta_0)$ give

$$
\Big(\frac{\partial\bar E}{\partial\theta}\Big)_{|\tau|} = -\lambda\,\tau_\perp\,\tau_\parallel,
\qquad
\Big(\frac{\partial\bar E}{\partial|\tau|}\Big)_{\theta} = -\lambda\,\frac{\tau_\perp^2}{|\tau|}.
$$

The first is the formula of the plan, with its sign, in the convention
$\theta = \mathrm{atan2}(\tau^x, \tau^z)$: a state held behind its target
($\theta < \theta_0$, $\tau_\perp < 0$, $\tau_\parallel > 0$) has a positive slope, so the
energy rises towards the target, which is why the state stays behind. The second says that
the state is not at the relaxed length of its own angle. The distance is second order in
the miss, and the energy it costs is fourth order, but a finite difference that ignores it
is off at first order in the miss. So the result carries the vector $\mathbf g$, and the
check is

$$
E_2 - E_1 \simeq \sum_{\text{held atoms}} \tfrac12\,(\mathbf g_1 + \mathbf g_2)\cdot(\boldsymbol\tau_2 - \boldsymbol\tau_1),
$$

with $\boldsymbol\tau$ measured in both states. Any two neighbouring constrained states of
one branch can be compared this way: two targets at one $\lambda$, or one target at two
$\lambda$. With a length row of target $\tau_0$ the vector gains
$-\lambda\,(\tau_\parallel - \tau_0)\,\hat{\mathbf e}_\parallel$.

Measured on the model SCF, between targets 4 degrees apart at $\lambda = 1$ Ry, where the
miss is 7 degrees (`check2.log` 2):

| reference of the finite difference | ratio to $E_2 - E_1$, four pairs |
|---|---|
| $\tfrac12(\mathbf g_1 + \mathbf g_2)\cdot\Delta\boldsymbol\tau$, measured $\boldsymbol\tau$ | 0.9984 to 0.9988 |
| $-\lambda\tau_\perp\tau_\parallel$ times the measured $\Delta\theta$ (no radial part) | 0.978 to 0.994 |
| $-\lambda\tau_\perp\tau_\parallel$ times the target $\Delta\theta_0$ | 1.036 to 1.061 |
| the first row with the sign reversed | $-0.998$ |

So the check can fail in three ways that matter: the sign, the targets taken for the
measured angles, and the missing radial part. The same model at one target and
$\lambda = 0.5, 1, 2, 4$ Ry gives ratios 1.0106, 1.0007, 1.0002, 1.0000 between
neighbours, and $\lambda\,\tau_\perp$ stays at 0.077 to 0.079, so the miss halves when
$\lambda$ doubles (7.0, 3.5, 1.7 degrees). Between $\lambda = 0.125$ and $0.25$ the ratio is
0.16, because at 0.125 the state left the branch (the miss is 229 degrees). The identity
holds along one branch only.

**What the result carries.** Two read-outs of `SCFResult`, both host arithmetic on
`self.ns` and `self.hubbard_setup.constraints`, with no new state in the loop.

- `SCFResult.ns_penalty_energy`: $\sum_c \tfrac{\lambda_c}{2}(w_c - t_c)^2$ in Ry at the
  final `ns`, for a collinear and for a spinor constraint, `None` without one. So
  $F$ = `total_energy + ns_penalty_energy`, and `total_energy` stays $E$.
- `SCFResult.orbital_constraints`: one frozen record per held doublet, with these fields.

| field | meaning |
|---|---|
| `atom`, `spin`, `is_minority` | the atom, the channel index that is held, and whether that channel has the smaller trace in the final `ns` |
| `theta_target`, `penalty`, `length_target` | $\theta_0$ in radians, $\lambda$ in Ry, $\tau_0$ or `None` |
| `tau` | $(\tau^z, \tau^x)$ measured |
| `length`, `theta` | $|\tau|$, and $\theta$ in radians, `None` when $|\tau|$ is below `THETA_THRESHOLD` |
| `tau_par`, `tau_perp` | $\tau_\parallel$, $\tau_\perp$ against the target |
| `gradient` | $\mathbf g = (\partial E/\partial\tau^z, \partial E/\partial\tau^x)$ in Ry |
| `slope_theta`, `slope_length` | $-\lambda\tau_\perp\tau_\parallel$ in Ry per radian, and $\mathbf g\cdot\hat{\mathbf e}_r$ in Ry, `None` when `theta` is |
| `potential` | $\lambda\,|\tau_\perp|$ in Ry, the size of the element the penalty adds between the target orbital and its partner |
| `penalty_energy` | the share of this doublet in `ns_penalty_energy` |
| `verdict` | `'held'`, `'opposite ray'` ($\tau_\parallel < 0$) or `'collapsed'` ($|\tau|$ below the threshold) |

The verdict is needed because $\tau_\perp = 0$ has three kinds of solution: the target
ray, the opposite ray $\theta_0 + \pi$, and $\boldsymbol\tau = 0$. In FeO the lowest state,
$a_{1g}$ along [111], has $\boldsymbol\tau = 0$ on this doublet (`check1.log` B, state (b):
`theta = None`), so it pays no penalty for any target. A run that falls there has a zero
penalty and a clean convergence, and only the verdict says that nothing is held. The length
row is the way to forbid it. The block between $a_{1g}$ and the doublet (the sheet, point 6)
needs the basis and is read with `result.orbital_order(basis)`.

**How accurate the slope is.** $\tau_\perp$ is read from the final `ns`, and the Stage 1.0
record shows two runs converged to `conv_thr = 1e-9` whose `ns` differ by 9e-5 to 9e-4
(the table "Holding a seeded solution"). So the error of $\mathbf g$ is $\lambda$ times
about 1e-4 to 1e-3, and it is relative to
$\lambda\,\tau_\perp$, which is the physical slope over $\tau_\parallel$ and does not
depend on $\lambda$. A smaller $\lambda$ gives a larger $\tau_\perp$ and a better relative
slope. The identity runs therefore use a small $\lambda$ and `conv_thr = 1e-11`.

## 3. Symmetry

**Nothing symmetrizes a Hubbard potential, and nothing should.** `NsSymmetry.apply` is
called in one place, `Calculation.finish_occupation_matrix`, on `ns`. `hubbard_terms`
builds `v_ns` from that averaged `ns`. The potential of $U$ is covariant because $E_U$ is
invariant. The penalty potential is covariant, $V^{pen}[g\,n] = g\,V^{pen}[n]$, exactly
when the penalty is invariant under every operation in force. Then the wedge sum and the
average are right as they are, and no extra average of the potential is added. The penalty
is quadratic in `ns`, and it is evaluated on the averaged matrix, after the wedge sum is
complete.

**The guard is on the direction, and this is not the same as the penalty.** An operation
$g$ takes the target angle $\theta_0$ of atom $i$ to $\theta_0 + 2\alpha$ or
$2\alpha - \theta_0$ on $g(i)$ (S7). The penalty depends on $\Gamma_\perp$ only through
$\Gamma_\perp\otimes\Gamma_\perp$, so it is invariant when the image is the target of
$g(i)$ modulo $\pi$. The state is kept only when it is the target modulo $2\pi$. Computed
on FeO, same target on both atoms, over the 12 operations (`check1.log` E):

| target $\theta_0$ | operations that keep the direction | operations that keep the penalty |
|---|---|---|
| 0 | 4: $E$, $i$, $C_2'[1\bar10]$ and its mirror | the same 4 |
| 120 degrees | 4 | the same 4 |
| 30 degrees | 2: $E$, $i$ | 4: $E$, $i$, $C_2'[10\bar1]$ and its mirror |
| 90 degrees | 2 | 4 |
| 0 on Fe1 and 120 on Fe2 | 2 | 2 |

For the target 30 degrees the two extra operations reverse the direction. A run under that
group of four averages a state at $\theta = 30$ to $\boldsymbol\tau = 0$ (computed: both
components below 1e-15, `check1.log` F), the penalty is then zero, and the run converges
with nothing held. This is a null result that cannot be told from a pass, so the guard
tests the direction.

**The guard.** `require_kept_targets(constraint, symmetry)` in `ftm.py`, called in
`Calculation._setup_hubbard` right after `self.hubbard_symmetry` is built, so it fires in
any order of the derived calculators and again after `at_positions` and `at_kpoints`. With
`hubbard_symmetry is None` (`nosym`, or a trivial group) there is nothing to test. It uses
`NsSymmetry.images`, which carries a whole `ns`-shaped array by each operation with the
atom map and the channel swap of a spin flip. With $\gamma_c$ the row $c$ placed at
`[spin, slot[c]]` of an `ns`-shaped array of zeros, three arrays must be invariant under
every operation, to 1e-8:

- $D = \sum_c \Gamma_{\parallel,c}$ over the direction rows (the target directions);
- $L = \sum_c \lambda_c\,t_c\,\gamma_c$ (the linear part of the penalty);
- $Q = \sum_c \lambda_c\,\gamma_c\gamma_c^T$ on the flattened rows (the quadratic part).

A failure raises `ValueError` and names the count of operations that break the target, the
largest residual, and the two routes: `Calculator.with_seed_group(starting_ns)` before
`with_orbital_constraint`, or `nosym`. The order matters, because `with_seed_group` builds
`self.calculation`, where the guard fires. A seed built on the target has the stabilizer
of the target or a smaller one, so the group of the seed keeps the target.

## 4. The refusals

| refusal | where | what fires it |
|---|---|---|
| odd $k$ with $p = 0$ | `build_constraints`, collinear branch (`hubbard/ftm.py`) | the real symmetric parts of both spin-diagonal blocks of the label vanish (below 1e-12). `ValueError`: the moment is identically zero on a collinear `ns` |
| a coupled $p = 1$ label | `build_constraints`, collinear branch | the spin-flip blocks of the label are not zero. `NotImplementedError`: its gradient has spin-flip blocks, which a collinear Hamiltonian cannot hold, so the collinear state would not be stationary for $F$ |
| a target the group does not keep | `require_kept_targets` in `Calculation._setup_hubbard` | point 3 |
| the Newton solver | `make_residual` (`scf/residual.py`), first lines | `calculation.hubbard.constraints is not None`, collinear and spinor alike. This is also the missing guard for `TENSOR_MOMENTS`: `_refuse_unmeasured_spinor_hubbard` does not look at it, so a spinor ultrasoft run with the card passes today, unmeasured |
| forces, stress, $dE/d\mathbf q$ | `reject_tensor_moment_constraint` (`forces/energy.py`), as today | it reads `calculation.hubbard.constraints`, so it fires for the new object with no change. Its text names `TENSOR_MOMENTS` only and gains the orbital constraint |
| `mixing_mode = 'robust'` | `_refuse_robust` (`scf/driver.py`), one more reason | any constraint on `ns`: the merit is $E$ and the fixed point is of $F$ (point 2). Not in the plan, open today for the spinor card |
| real-time propagation | the entry that calls `refuse_an_updated_hubbard` (`realtime/propagate.py`, `realtime/orders.py`) | `HubbardMotion.build` takes `hubbard_terms(ns)`, so the penalty potential would be propagated as if it were physical. Not in the plan, open today for the spinor card. The implementer confirms the entry point before placing it |

Four more guards belong to the regime and not to the plan's list.

- `nspin = 1` with any collinear constraint: `build_constraints`, by name (the halving rule
  of the per-channel energy is not measured with a penalty).
- A spinor run whose `HubbardInput` carries orbital constraints (it can arrive through
  `with_spin(4)`): `build_constraints`, by name.
- `require_an_ultracell_regime` (`ultracell/driver.py`) reads the input field
  `hubbard.tensor_moments` and not the resolved object, so it gains the new input field.
- Two rows on the same atom, channel and doublet: `ValueError` in `build_constraints`.

**Which card labels pass**, computed from `moment_matrices` (`check3.log`). The collinear
$\Gamma_s$ of a label is the real part of its spin-diagonal block $ss$; the value from the
two blocks equals `decompose` on the packed collinear matrix to 1.3e-15.

| class, $l = 2$ (100 labels) | count | labels |
|---|---|---|
| held, $\Gamma_\uparrow = \Gamma_\downarrow$ | 15 | $(0,0,0)$, $(2,0,2)_t$, $(4,0,4)_t$ |
| held, $\Gamma_\uparrow = -\Gamma_\downarrow$ | 1 | $(0,1,1)_0$, the spin moment of the shell along $z$ |
| identically zero | 10 | $(1,0,1)_t$, $(3,0,3)_t$ |
| spin-flip blocks | 74 | every other $p = 1$ label, $(0,1,1)_{\pm1}$ included |

For $l = 1$ the counts are 6, 1, 3 and 26 of 36. So the rule of the plan is confirmed, and
the test is the matrix itself and not a list of labels. $(0,1,1)_0$ has no spin-flip block,
so by the stated reason it passes. The moments $(2,1,r)$ and $(4,1,r)$ that a collinear
matrix carries (CONVENTIONS.md (v)) can be read and cannot be held. The card keeps its
normalization (`scale` $= \sqrt{2(2l+1)}$) and its one `tensor_moment_penalty`.

**What needs no guard.** `run_nscf`, the bands, the projected density of states, the KPM
traces and the velocity rebuild the Hamiltonian from `calculation.hubbard_terms(ns)`, so
they see the Hamiltonian of the held state, penalty included, which is the consistent
choice. The transverse susceptibility refuses already
(`require_a_transverse_regime` reads `coefficients["constraints"]`). A checkpoint stores no
constraint: `state_fingerprint` holds shapes, so a state written under one target resumes
under another. This is the warm start that the scans of point 6 use, and the result says
how far the run moved (`ns_distance_from_start`).

## 5. The call

**The constraint belongs to the system.** Every existing guard reads
`calculation.hubbard.constraints`, and the consumers above rebuild the Hamiltonian from the
`Calculation`. A `get_scf(orbital_constraint=...)` option would leave
`calculation.hubbard.constraints` at `None`, so `get_forces()` after it would differentiate
$E$ at a state that is stationary for $F$, in silence, and `get_bands()` would drop the
penalty potential. So the constraint is a static field of `HubbardInput`, next to
`tensor_moments`, and the user reaches it through a derived calculator. This fits
`.claude/rules/calculator.md`: nothing mutates, the new calculator has an empty cache, no
new name enters `SHARED_OPTIONS`, and no physics lives on the facade.

```python
calc = Calculator.from_keywords(...)                       # FeO, nspin = 2, a U on Fe 3d
basis = OrbitalBasis.from_calculation(calc, reference={2: X, 3: X})

seed = seed_occupations(calc.calculation, {2: (...), 3: (...)})
kept = calc.with_seed_group(seed)                          # or nosym in the input
held = kept.with_orbital_constraint(
    basis, {2: (0, theta_a), 3: (0, theta_b)},             # atom: (doublet, theta in radians)
    penalty=1.0, channel="minority", length=None)
result = held.get_scf(starting_ns=seed_occupations(held.calculation, {...}))
result.orbital_constraints                                 # the records of point 2
free = held.without_orbital_constraints()                  # release, the held state as a seed
```

- `Calculator.with_orbital_constraint(basis, targets, penalty=1.0, channel="minority",
  length=None)`: `targets` maps an atom to `(doublet, theta)`, with `doublet` the multiplet
  index of the basis and `theta` in radians, the angle of `orbital_order` and of
  `doublet_seed`. `channel` is `'minority'`, `'majority'`, `'sum'` (the same $\Gamma$ in
  both channels) or a spin index 0 or 1. `length` is `None`, a number, or a map per atom.
  The method is one delegation, as `with_seed_group` is: it returns
  `self._derived(self.system.with_orbital_constraints(entries), seed=True)` with
  `entries = orbital_constraint_entries(self.calculation, basis, targets, penalty, channel,
  length)`. That function lives in `hubbard/ftm.py`, off the facade, as `seed_operations`
  serves `with_seed_group`. It resolves the channel from `calculation.starting_ns()`, reads
  the vectors from the basis, refuses a multiplet that is not a doublet and an atom with no
  $U$, and merges with the entries the system already has. A second call adds atoms, and a
  repeated atom and doublet replaces its entry. The converged
  state of the parent crosses as a starting point, which is what a walk along $\theta_0$
  wants. Which of that state and an explicit `starting_ns` `run_scf` takes when both are
  there is read in `run_scf` before the walk is used.
- `Calculator.without_orbital_constraints()`: the same with no entries.
  `scf/continuation.py` `_constraints` gains the orbital constraint, so the release is said
  aloud as the release of a held magnetization is.
- `System.with_orbital_constraints(entries)`: `dataclasses.replace` of `hubbard`.
- `HubbardInput.orbital_constraints: tuple = ()`, hashable, one entry
  `(atom, spin, a, b, theta, penalty, length)` with `a` and `b` tuples of `2l + 1` floats.
  The entry stores the two vectors and not the basis, so the system stays a static pytree
  and the result can read $\boldsymbol\tau$ in the frame the constraint was built in.
- `build_hubbard_setup` passes the entries to `build_constraints`, which returns a
  `CollinearConstraint` (the arrays of point 1, plus the entries for the read-out) in a
  collinear run and the existing `TensorMomentConstraint` in a spinor run.
  `setup.constraints` stays one attribute, so every `is None` test keeps its meaning.
  `constraint_energy` dispatches on `ns.shape[0]`.

There is no card and no `from_keywords` keyword in the first pass: an entry needs the
vectors of a basis, and the basis needs a built system. The guide says so.

**The value of $\lambda$.** The default is 1.0 Ry, the default of `tensor_moment_penalty`.
How to choose it, with the reasons:

- A penalty does not reach its target. The miss is
  $\tau_\perp = -(\partial\bar E/\partial\theta)/(\lambda\,\tau_\parallel)$, about
  $\tau_\perp/\tau_\parallel$ radians, and it halves when $\lambda$ doubles. The energy and
  the slope are reported at the measured angle, so a miss costs nothing as long as the
  measured angles sample the region one wants.
- $\lambda$ has a lower bound: the held state is stable when
  $\lambda\,\tau_\parallel^2 + \partial^2\bar E/\partial\theta^2 > 0$. Below it the state
  leaves the branch (the model at $\lambda = 0.125$ Ry). Near a maximum of
  $\bar E(\theta)$ this is the bound that matters.
- $\lambda$ has an upper bound from the SCF. The penalty adds a feedback
  $\lambda\,|\chi|$ on one mode, with $\chi = d\tau_\perp/dh$ the response of the doublet
  to the field of $\Gamma_\perp$. On the model, $\chi = -2.97$ per Ry, and plain linear
  mixing at $\beta = 0.3$ converges for $\lambda \le 1$ Ry and not for $\lambda \ge 2$; at
  $\beta = 0.1$ it converges up to 4 Ry and not at 8 (`check2.log` 4, 5). The loop of the
  code is Broyden and should do better, but the direction is the same: a stiffer penalty
  wants a smaller `mixing_beta`. This is a model, and the FeO numbers are to be measured.
- The relative error of the slope does not improve with $\lambda$ (point 2).

So: 1 Ry to hold a state, 0.25 Ry for an identity check, and a rerun at $2\lambda$ when the
verdict is not `'held'` or the miss is larger than the spacing of the targets. An estimate
for FeO at 2x2x2, not measured: the 15.0 mRy between (c) and (d) of the record, put on the
cubic quartic of point 6, gives a slope of about 5 mRy per radian at 30 degrees. With
$|\tau| = 0.7$ this is $\tau_\perp$ of about 0.007 and a miss of about 0.6 degrees at 1 Ry,
and 0.03 and 2.3 degrees at 0.25 Ry.

## 6. The checks that could fail

**FeO first: one $\boldsymbol\tau$, two states.** States (c) and (d) of the record have the
same $\boldsymbol\tau$ and differ in the block between $a_{1g}$ and the doublet. In the
basis of `OrbitalBasis` with the cubic reference (doublet 0 is the $t_{2g}$-derived pair,
multiplet 2 is $a_{1g}$, whose vector is $-(xy+yz+zx)/\sqrt3$), with
$\mathbf m = (\langle a_{1g}|n|a\rangle, \langle a_{1g}|n|b\rangle)$ of the minority block
and $\chi_m$ its angle (`check1.log` G):

| state | $\theta$ | $|\tau|$ | $\chi_m$ |
|---|---|---|---|
| (c) measured, $a_{1g}[11\bar1]$ | 0 | 0.706 | 0, $\mathbf m = (+0.342, 0)$ |
| (d) measured, $xy$ | 0 | 0.687 | 180, $\mathbf m = (-0.396, 0)$ |
| ideal $a_{1g}[11\bar1]$, $[1\bar11]$, $[\bar111]$ | 0, 120, 240 | 0.889 | 0, 240, 120 |
| ideal $xy$, $zx$, $yz$ | 0, 120, 240 | 0.667 | 180, 60, 300 |
| ideal $a_{1g}[111]$ | none | 0 | none |
| $(xy - zx)/\sqrt2$ and its two images | 60, 300, 180 | 1 | none, $\mathbf m = 0$ |

A real orbital of the $t_{2g}$ shell is $\cos\beta\,|a_{1g}\rangle + \sin\beta\,(\cos\chi\,
|a\rangle + \sin\chi\,|b\rangle)$, with $|\tau| = \sin^2\beta$ and $\theta = 2\chi$. So the
disk of $\boldsymbol\tau$ is covered twice: $\chi_m = \theta/2$ on one sheet and
$\theta/2 + 180$ degrees on the other, and the two sheets meet at the rim $|\tau| = 1$,
where $\mathbf m = 0$. The three diagonals are at $\theta = 0, 120, 240$ degrees, and the
way from one to the next goes over the rim at $\theta = 60, 180, 300$, where the sheet
changes. As a picture of what to expect, and only that: with the cubic quartic
$xy^4 + yz^4 + zx^4$ as the single-ion energy, each meridian $\theta$ between 0 and 60
degrees has one minimum in $\beta$, at 70.6, 71.4, 74.2, 80.3, 90.0 degrees for
$\theta = 0, 15, 30, 45, 60$, with a maximum between it and the pole. So a state held in
direction only should stay in that valley and should not slide to $a_{1g}[111]$, and
$E(\theta)$ along the valley has minima at the three diagonals and maxima at the rim, the
$\cos3\theta$ of the plan. Whether FeO does this is the first thing the protocol measures.

Two rules follow for every check below. A seed is built on a named sheet. And two states
are compared only when their $\chi_m$ says they are on one sheet, or when both are on the
rim side of a crossing with $\mathbf m$ reported.

**The seed on a sheet.** $v(\theta) = \cos\beta_0\,u + \sin\beta_0\,(\cos\chi\,a + \sin\chi\,
b)$ with $u$ the $a_{1g}$ vector of the basis, $\beta_0 = 64$ degrees and $\chi$ the one of
$\theta/2$, $\theta/2 + 180$ that is nearest to 0, 240 or 120 degrees (the $\chi_m$ of the
three diagonals). At $\theta = 0$ its overlap with the occupied minority orbital of (c) is
0.998. The rule gives $\chi = 15$ degrees at $\theta = 30$ and $\chi = 255$ at
$\theta = 150$, and it changes sheet at $\theta = 60$ (29.5 at 59, 210.5 at 61). Computed
with `NsSymmetry.images` (`check1.log` H): the seed at 30 degrees on both atoms, carried
by the threefold operation with $\alpha = 240$ degrees, is the seed of the rule at 150
degrees to 1.2e-14, and is 0.72 away from the seed on the other sheet at 150. The seed at
30 is kept by $E$ and $i$ only, and the seed at 0 by the four operations that keep the
target 0, so `with_seed_group` of such a seed gives a group that keeps its target. It goes
into `seed_occupations` as `(np.ones(5), [1, 0, 0, 0, 0],
complete_orbitals(v))`, on both atoms. For a target on the rim the seed is
`doublet_seed`.

**Unit checks, no SCF** (`tests/unit/test_orbital_constraint.py`, fast, FeO built without a
run where possible):

1. *The collinear potential is not zero.* `hubbard_potential` with and without the
   constraint on an `ns` whose $\boldsymbol\tau$ is off the target: the difference equals
   $\lambda\,w\,\Gamma$ at `[spin, slot]` to 1e-14, its norm is $\sqrt2\,\lambda\,|w|$, and
   it is zero in the other channel and on the other slot. An `ns` on the target gives zero,
   which is right, so the test must use an off-target one. The same difference is asserted
   on `HubbardTerm.vns` through `Calculation.hubbard_terms`, and `eth` is asserted equal
   with and without the constraint.
2. *The gradient.* `jax.grad` against the formula, symmetric to 1e-14, real, and a finite
   difference along a symmetric direction. The form $2N_{01}$ is shown to give an
   antisymmetric part of norm $\sqrt2$, as the record of why $\Gamma_x$ is written out.
3. *The channel.* On FeO the entry of Fe1 has `spin = 1` and that of Fe2 `spin = 0`.
4. *The values.* $\tau_\perp = \sin(\theta - \theta_0)$ and
   $\tau_\parallel = \cos(\theta - \theta_0)$ on doublet seeds, and the read-out on the
   stored `ns` of (c): $\boldsymbol\tau = (0.7057, 0)$, verdict `'held'` for the target 0
   and `'collapsed'` on the stored `ns` of (b).
5. *The guards*, each shown to fire, and each with the neighbouring case that passes:
   - the label $(1,0,1,0)$ refused as zero, $(2,1,2,0)$ refused for its spin-flip blocks,
     $(2,0,2,0)$ and $(0,1,1,0)$ built;
   - the target 30 degrees under the full group of FeO refused, and under the group of
     four that keeps only its line refused too (this is the case a guard on the penalty
     would pass), and accepted under $\{E, i\}$; the target 0 accepted under its group of
     four;
   - `make_residual` refuses the collinear constraint and the spinor card;
   - `get_forces`, `get_stress` refuse the collinear constraint;
   - `mixing_mode = 'robust'` refuses it; `nspin = 1` and a spinor run refuse it;
   - a multiplet that is not a doublet refuses (the existing guard of `doublet_vectors`).

**SCF checks on FeO** (a slow file, `tests/regression/test_feo_held_orbital.py`; the runs
are made by hand on D22 first and their numbers set the bounds, which a Fable reader sees
before they are committed). Identities use 2x2x2, where an energy difference is ten times
too large and an identity does not care.

6. *The constraint moves the state.* Seed on the sheet of (c) at $\theta = 30$ degrees on
   both atoms. The free run from this seed is the control, and where it ends is measured
   and not assumed (the expectation is the diagonal at 0, state (c)). The held run at
   $\theta_0 = 30$ degrees must end with verdict `'held'`, with $\theta$ closer to 30
   degrees than to the angle of the control by a margin set from the measured numbers, a
   positive `ns_penalty_energy`, and an energy above the control. Then the release: `without_orbital_constraints()` from the held state must
   leave it (`ns_distance_from_start` far above the distance between two converged copies
   of one state, which the record puts at 1e-4 to 9e-4). Stage 1 measured that plain
   mixing holds (c) from its own seed, so a target of 0 would prove nothing.
7. *The slope against the energy.* Targets 20, 25, 30, 35, 40 degrees at one $\lambda$,
   each from the seed of its own angle, `conv_thr = 1e-11`. For each neighbouring pair,
   $E_2 - E_1$ against $\sum_{atoms}\tfrac12(\mathbf g_1 + \mathbf g_2)\cdot\Delta
   \boldsymbol\tau$ with measured $\boldsymbol\tau$. The model gives 0.15 per cent for
   steps of 4 degrees; the bound is set from the measured FeO numbers. The same sum
   against the targets, and with the sign reversed, is recorded as the control that the
   bound would reject.
8. *The same at one target and several $\lambda$*: $\lambda = 0.25, 1, 4$ Ry at 30 degrees.
   The miss must fall as $1/\lambda$ ($\lambda\,\tau_\perp$ constant to a few per cent), and
   $E(\lambda_2) - E(\lambda_1)$ must match the same sum. The iteration counts are recorded
   against $\lambda$, which is the measurement behind the advice on `mixing_beta`.
9. *Two atoms, two targets.* $(\theta_A, \theta_B) = (30, 0)$ and $(30, -30)$ degrees
   against $(30, 30)$: the sum over atoms with a different gradient on each.
10. *The total has no penalty in it, by a route with no eigenvalue sum.* The frozen-state
    energy of the forces, `frozen_energy` (or `energy_at`) on the free calculation
    (`without_orbital_constraints().calculation`) at the states of the held run, against
    `result.total_energy`. The same comparison on a free run gives the floor. A penalty
    that leaked into the total would show as $\lambda\,\tau_\perp^2$, 1e-4 Ry or more at
    $\lambda = 0.25$ Ry.
11. *The group route.* The run of check 6 under `with_seed_group` (the group $\{E, i\}$)
    against the same under `nosym`: the same energy to `conv_thr` and the same
    $\boldsymbol\tau$. Then covariance: the target 150 degrees with the seed of the rule
    (the sheet of $a_{1g}[1\bar11]$) is the threefold image of the run at 30 degrees, as
    computed above, and gives the same energy to `conv_thr`.

**The FeO protocol, in runs.** Everything is `nosym` except check 11. A 2x2x2 seeded run
takes 34 to 58 s on one D22 slot for 12 to 59 iterations; a held run may need more
iterations, so two to four minutes each is the working figure.

| step | runs at 2x2x2 | $\lambda$ (Ry) |
|---|---|---|
| free control from the 30 degree seed | 1 | none |
| held at 30, and its release | 2 | 1 |
| targets 20, 25, 35, 40 (30 at 0.25 Ry is in the next row) | 4 | 0.25 |
| $\lambda$ scan at 30 (the run at 1 Ry is the held run above) | 2 | 0.25, 4 |
| two targets | 2 | 0.25 |
| group route and covariance | 2 | 1 |

This is 13 SCFs, under an hour of one slot. The numbers that are recorded as physics need
4x4x4 (64 k-points, about eight times the cost of an iteration, and Stage 1 needed 60
iterations for (c) there): $E(\theta, \theta)$ along the valley at
$\theta = 0, 10, \dots, 60$ degrees (7 runs, the rim at 60 seeded with `doublet_seed`), one
run at 120 for the period, and six points of $E(\theta_A, \theta_B)$ off the diagonal, for
example $(0, 120)$, $(0, 240)$, $(0, 60)$, $(60, 180)$, $(30, 150)$, $(30, 270)$. This is
14 runs of 10 to 20 minutes, a job for D22 or for one array on the cluster, proposed with
its command and not started by the implementer. Each point records $E$, the records of
point 2, $\chi_m$ per atom, the gap and the iteration count. A point whose verdict is not
`'held'`, or whose $\chi_m$ left the sheet of its seed, is recorded as such and is not
fitted.

## What changes in the plan

- The slope $dE/d\theta = -\lambda\tau_\perp\tau_\parallel$ is the derivative at a fixed
  length. The stationary state also has $\partial E/\partial|\tau| =
  -\lambda\tau_\perp^2/|\tau|$. The check is in the $\tau$ plane.
- "A target that the group in force does not keep" means the direction, modulo $2\pi$. A
  test of the penalty passes a group that averages the state away.
- "$|\tau|$ is free" has a consequence in FeO: the lowest state has $\boldsymbol\tau = 0$
  and pays no penalty. The result carries a verdict, and the length row exists for this.
- The doublet $\boldsymbol\tau$ does not fix the state in FeO. $E(\theta_A, \theta_B)$ is
  defined on a named sheet, and the way between two diagonals crosses the rim.
- Two more refusals: `mixing_mode = 'robust'` and the real-time propagation. Both are
  missing today for the spinor `TENSOR_MOMENTS`.
- The collinear card accepts $(0,1,1)_0$ as well, by the stated reason. Every other
  $p = 1$ label has spin-flip blocks.
- The penalty of a constraint on `ns` gets a place on the result, which it never had.

## What is open

- No SCF of the code was run. The valley of FeO, the sheet a seed lands on, the miss and
  the iteration count against $\lambda$ are expectations from two models.
- The stability bound in $\lambda$ comes from linear mixing on the model. The Broyden loop
  was not tried.
- The cubic quartic is a picture of the single-ion energy. DFT+U makes an integer filling
  of any orbital metastable, so states off the valley may converge too.
- `require_kept_targets` was computed on FeO, where no operation swaps the two channels.
  The channel swap of `NsSymmetry.images` under `use_spinflip` is Stage 1's and was not
  run with a constraint.
- Each target is a new static field on `System` and so a new `Calculation`, with its
  setup and its compiled kernels. What a new target costs before the first iteration is
  not known, and the protocol records it (the time to the first iteration of the second
  target against the first). If it is large, the target and $\lambda$ move from the static
  entry into arrays that the potential reads, which changes no formula of this note.
- The entry point of the real-time refusal, and whether `frozen_energy` reaches an
  ultrasoft collinear run with a $U$ at the floor needed by check 10, are read and not run.

## Implementation order

1. `hubbard/ftm.py`: `CollinearConstraint`, `collinear_constraint_energy`, the collinear
   branch of `build_constraints` (orbital entries and card labels, with the refusals of
   point 4), the dispatch in `constraint_energy`, `measured_moments` for the collinear
   object, the read-out of the records, `require_kept_targets`,
   `orbital_constraint_entries`.
2. `hubbard/manifold.py`: `HubbardInput.orbital_constraints`, passed through
   `build_hubbard_setup`. `system/builder.py`: `System.with_orbital_constraints`.
3. `hubbard/energy.py`: the three lines in the collinear branch of `hubbard_potential`.
   Unit checks 1 to 4 pass here, before any driver change.
4. `scf/driver.py`: the call of `require_kept_targets` in `_setup_hubbard`, the reason in
   `_refuse_robust`, the two properties of `SCFResult`. `scf/residual.py`: the guard in
   `make_residual`. `forces/energy.py`: the text of the refusal. `ultracell/driver.py`,
   `scf/continuation.py` and the real-time entry: the small additions. Unit check 5.
5. `calculator.py`: `with_orbital_constraint` and `without_orbital_constraints`, one
   delegation each.
6. The `trap-check` skill on the diff, then a Fable reader on the code and on the bounds.
7. The 2x2x2 protocol on D22 through `slot.sh`, with `PYTHONPATH` on the worktree. The
   bounds of the slow file come from it. The slow file is listed for the user and not run.
8. The five deliverables of a stage that adds a call, each checked with the `phase-audit`
   skill:
   - the number: the measured table in `notes/spin-orbital/stage2/CODE.md` and its
     section in `PLAN.md` section 3;
   - the row of the README feature table, with its `QE` and `Elk` ticks read in the
     sources by the `reference-source` agent (the expectation, to be confirmed: `pw.x` has
     neither the constraint nor the quantity, and Elk's `tm3fix` is the fixed tensor
     moment of a spin-polarized spinor run and not a pseudospin direction);
   - the guide section in `docs/guide/dft-plus-u.md` with an executed snippet, and its
     Limits rows ("A fixed tensor moment in a collinear run" is no longer an error for
     the labels that pass), with `.claude/rules/scope.md`;
   - the notebook, extended or new, about the physics only: $E(\theta)$ of FeO with one
     figure, under ten minutes;
   - the timing: the iterations and the time of a held run against the free run from the
     same seed, with the statement that neither reference code has the call.

   The lift of the collinear card follows the `lift-a-refusal` skill. The 4x4x4 runs are
   proposed with their command.
