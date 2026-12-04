Theory: discretisation
======================

Grid
----

The domain :math:`[-L/2, L/2]^2` is discretised by :math:`N \times N`
cell-centred nodes with :math:`\Delta x = L/N`. Coordinates are

.. math::

   x_i = -L/2 + \Delta x/2 + i\,\Delta x, \qquad i = 0, \dots, N-1,

and the mesh is built by :func:`src.utils.grid.grid_coords`. Axis 0 is the
sliding direction :math:`X`; axis 1 is :math:`Y`.

Pressure is Dirichlet outside the domain: the ghost value mirrors the
interior with a minus sign, :math:`p_{\text{ghost}} = -p_{\text{interior}}`.
For a face between an interior cell and the boundary this gives
:math:`(p_i - p_{\text{ghost}})/\Delta x = 2 p_i/\Delta x`, so the boundary
face weight is doubled. The exact fluid diagonal
(:func:`src.solvers.linear.compute_fluid_diagonal`) applies the same factor,
which is what keeps the diagonal splitting exact.

Face conductivities
-------------------

The fluid term uses harmonic averaging of :math:`h^3` on faces, with the gap
extrapolated linearly into ghost cells and floored at half the interior value:

.. math::

   h_{\text{ghost}} = \max\left(2 h_0 - h_1,\ \tfrac{1}{2} h_0\right),

.. math::

   h^3_{E} = \frac{2\, h^3_{i+1}\, h^3_i}{h^3_{i+1} + h^3_i + \varepsilon}.

The harmonic mean keeps the face conductivity positive even for nearly
touching surfaces, which preserves positive definiteness. Linear
extrapolation keeps the face flux second-order accurate.

Couette entrainment
-------------------

:math:`\beta\,\partial_x h` uses second-order central differences in the
interior and second-order one-sided differences at the boundary
(:func:`src.physics.lubrication.compute_couette_term`). The same stencils give
the tangential forces in :func:`src.physics.lubrication.compute_tangential_forces`.

Elasticity by FFT
-----------------

The Love cell integral is evaluated analytically over each source cell on the
:math:`2N \times 2N` padded grid
(:func:`src.physics.elasticity.elastic_green_space`), transformed once with
``rfft2``, and applied by zero-padding the pressure, multiplying in Fourier
space and transforming back
(:func:`src.physics.elasticity.compute_deformation`). Zero padding prevents
the periodic wrap-around of the convolution from contaminating the contact.

The scalar kernels used by the preconditioner are:

.. math::

   K_{00} &= \frac{8\,\Delta x}{\pi^2}\ln\left(1 + \sqrt{2}\right)
           \quad\text{(self-influence, includes } 2/\pi^2\text{)},\\
   K_{10} &\approx 1.03805\,\Delta x
           \quad\text{(edge neighbour, no } 2/\pi^2\text{)},\\
   K_{\text{el}} &= \frac{2}{\pi^2}\left(K_{00}^{\text{raw}} - K_{10}^{\text{raw}}\right)
           \approx 0.50406\,\Delta x
           \quad\text{(Haar detail stiffness)}.

Time stepping
-------------

Each step solves :eq:`linear-system` with :math:`h` frozen at the previous
step, so the system is linear in the pressure. The topology is advanced
*before* the gap is stamped: the end-of-step shift feeds both the stored gap
and the :math:`\Delta s` term of the right-hand side. The chunk loop
(`src/physics/engine.py`) and the eager initialization loop use the same
convention.

The operator is applied matrix-free by
:func:`src.physics.residuals.apply_linear_operator`; the dense matrices exist
only on the coarsest multigrid level.

Multigrid preconditioner
------------------------

:func:`src.solvers.linear.solve_pressure` builds a geometric hierarchy of
:math:`N/2^l` grids. The number of levels targets a coarsest grid of
:math:`N/32`, clamped to :math:`[32, 128]` (see
:func:`src.solvers.linear.get_multigrid_levels`).

- **Restriction** is 2x2 arithmetic averaging; **prolongation** is
  piecewise-constant injection. The adjoint of prolongation is the 2x2 block
  *sum*, so restriction differs from it by only the constant averaging factor;
  that factor preserves symmetry of the composite preconditioner.
- **Coarsest level**: the elastic and fluid operators are assembled densely
  and factorised with Cholesky. The elastic part is step-invariant (one build
  per run); the fluid part changes with :math:`h` and is rebuilt every solve.
- **Smoothing** uses weighted Jacobi with the exact fluid diagonal plus an
  elastic diagonal, swept with the SRJ weights ``OMEGAS_SRJ_M3``.

Elasticity-dominated levels switch to the **Haar detail-split** smoother
(:func:`src.solvers.linear.jacobi_smooth`, `haar=True`). The elastic term
there acts only on the 2x2-block detail component, with stiffness
:math:`K_{\text{el}}`, and the update is scaled by the per-block
D-orthogonal detail inverse

.. math::

   W g = D^{-1}\left(g - P\,\frac{R(D^{-1} g)}{R(D^{-1})}\right).

Two properties matter: :math:`R(Wg) = 0` (updates never touch block means, so
the coarse correction survives post-smoothing) and
:math:`0 \preceq W \preceq D^{-1}`, so the smoothed operator stays bounded by
2. Detail sweeps use ``OMEGAS_CHEB_M3``.

The per-level dispatch predicate is
:func:`src.solvers.linear.haar_level_pred`: it fires when the
elasticity-dominated footprint (:math:`h_l < m\,h^*_l`) exceeds a disk of
radius ``r_contact``. Because :math:`h^*_l \sim \Delta x_l`, coarse levels
switch earlier than fine ones: intermediate grids run the Haar smoother while
the fine grid keeps the cheaper SRJ smoother. The dispatch is a runtime
``lax.cond``, so changing ``haar_margin`` does not recompile the chunk loop.

Conjugate gradients
-------------------

:func:`src.solvers.linear.solve_pressure` calls
``jax.scipy.sparse.linalg.cg`` with the V-cycle as preconditioner, a relative
tolerance on each lane's own right-hand side, and the previous step's
solution as warm start. ``--count_iterations`` swaps in
:func:`src.solvers.krylov_diagnostics.cg_diagnostic`, which performs the same
arithmetic but additionally reports the iteration count; it has no
implicit-difference VJP, so it is forward-only.
