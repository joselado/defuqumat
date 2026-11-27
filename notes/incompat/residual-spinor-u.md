# Residual (Newton-Krylov) solver x spinor DFT+U: the complex `ns` carried as pairs (draft, numbers pending)

**The defect** (`notes/incompat/I72.md`, "Under a Hubbard U"). A spinor `ns` is complex, `(4, nslot,
ldmx, ldmx)`, all four spin blocks stored (`new_ns_nc`'s layout, the two off-diagonal blocks each other's
conjugate transpose). The mixing loop packs it with `driver._pack_ns`, a view of the complex array as its
own real type, so each entry's real part is followed by its imaginary part, and Anderson acts on both.
`ScfResidual.pack` cast it with `dtype=float` and `ScfResidual.flatten` took `jnp.real(ns)`, so the
residual's state kept the real part only and its `F` was not the loop's map. Both former guards in
`make_residual` (a spiral with a U, and any noncollinear run with a U) existed for this.

**The fix** (`defuqumat/scf/residual.py`). `ScfResidual.ns_complex`, set in `make_residual` from the
dtype of `starting_ns()`, puts `2 prod(ns_shape)` numbers in the state: `pack` calls `driver._pack_ns`
itself (a real `ns` handed to a spinor state is promoted to complex first), `flatten` stacks
`(real, imag)` on a last axis, which is the same order, and `unpack` rebuilds the complex number with
`jax.lax.complex` in the precision of `x`. Same degrees of freedom as the loop: all four blocks, so the
off-diagonal content counts twice in the Euclidean norm GMRES uses, exactly as it does in the loop's
packed vector. The Kerker preconditioner passes the tail of the state through at `beta = 1`, so the `ns`
block is not preconditioned in either form. A collinear `ns` is real and keeps its old packing.
