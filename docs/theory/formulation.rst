Theory: the dimensionless model
===============================

This page states the model as the code implements it and maps each symbol to
the configuration field that carries it. The derivation of the dimensionless
form is that of Liu et al. (2022).

Variables
---------

- :math:`p(\mathbf{x}, t)` — pressure, `SimulationState.p`.
- :math:`h(\mathbf{x}, t)` — gap, `SimulationState.h`.
- :math:`w(\mathbf{x}, t)` — elastic surface deformation,
  `SimulationState.w`.
- :math:`D(t)` — rigid-body separation, `SimulationState.D`.
- :math:`V(t) = \dot D` — rigid-body velocity, `SimulationState.V`.
- :math:`s(\mathbf{x}, t)` — rigid topography (base shape plus roughness plus
  pattern), evaluated at the current sliding shift.
- :math:`\mathrm{St}` — Stokes number, `PhysicsConfig.stokes`.
- :math:`\beta` — sliding speed, `PhysicsConfig.beta_sliding`.

Gap and elasticity
------------------

The gap is the sum of the rigid separation, the topography and the elastic
deformation:

.. math::
   :label: gap

   h(\mathbf{x}, t) = D(t) + s(\mathbf{x}, t) + w(\mathbf{x}, t).

The deformation is a convolution of the pressure with the Love cell-integral
Green's function on the zero-padded grid:

.. math::
   :label: elasticity

   w(\mathbf{x}) = \frac{2}{\pi^2}
   \int_\Omega K(\mathbf{x} - \mathbf{x}')\, p(\mathbf{x}')\, d\mathbf{x}'.

:eq:`elasticity` is evaluated by real FFTs on a :math:`2N \times 2N` padded
domain; see :doc:`discretization`.

Reynolds equation
-----------------

The semi-implicit scheme advances

.. math::
   :label: reynolds

   \partial_t h + \beta\,\partial_x h
   - \mathrm{St}\,\nabla\cdot\left(h^3 \nabla p\right)
   = \mathrm{St}\,\frac{\theta}{h},

where :math:`\theta` is `PhysicsConfig.thermal_factor` (nonzero only for the
`leidenfrost` scenario). The conductivity :math:`h^3` is frozen at the
previous step, while the pressure is implicit: this is the source of the
linear system solved each step.

Moving topography
-----------------

For a pattern that slides with the surface, the topography depends on
:math:`x_{\mathrm{shift}}`, which advances by :math:`2\beta\,\Delta t` per
step. The gap identity :eq:`gap` then implies

.. math::

   h^{n+1} - h^n
   = \Delta t\, V^{n+1} + \Delta s + \left(w^{n+1} - w^n\right),
   \qquad \Delta s = s^{n+1} - s^n .

The code advances the shift first and stamps the end-of-step geometry, and the
Reynolds balance pays for :math:`\Delta s` exactly. Without that term the
stored gap lags the geometry by one shift increment and the discrete mass
balance is violated by :math:`\Delta s`.

Stepping the system
-------------------

Substituting :eq:`elasticity` and the gap identity into :eq:`reynolds` gives
the linear system solved each step:

.. math::
   :label: linear-system

   w\left(p^{n+1}\right)
   - \Delta t\,\mathrm{St}\,\nabla\cdot\left(h^{n\,3}\nabla p^{n+1}\right)
   = w^n - \Delta t\,V^{n+1} - \Delta s
   - \Delta t\,\beta\,\partial_x h^n
   + \Delta t\,\mathrm{St}\,\frac{\theta}{h^n}.

The left-hand side is :func:`src.physics.residuals.apply_linear_operator` and
the right-hand side is :func:`src.physics.residuals.build_rhs`.

Two-lane pressure split
-----------------------

Because :eq:`linear-system` is linear in the pressure and the velocity enters
only through the constant term :math:`-\Delta t\,V^{n+1}`, the solution can be
split as

.. math::

   p^{n+1} = p_0 + V^{n+1} p_V, \qquad
   A p_0 = b_0, \qquad A p_V = -\Delta t\,\mathbf{1}.

Both lanes share the operator and the preconditioner. The scheme then picks
the velocity:

**Load control** requires the integrated load to match a target:

.. math::

   V = \frac{F_{\text{target}} - \int p_0\,dA}{\int p_V\,dA}.

**Inertial** applies Newton's second law with an implicit velocity update.
With rigid-body mass :math:`M` (`PhysicsConfig.mass`) and external load
:math:`F_{\text{ext}} = F_{\text{target}}`,

.. math::

   M\,\frac{V^{n+1} - V^n}{\Delta t}
   = \int p^{n+1}\,dA - F_{\text{ext}}
   \;\Longrightarrow\;
   V^{n+1}
   = \frac{M V^n + \Delta t\left(\int p_0\,dA - F_{\text{ext}}\right)}
          {M - \Delta t \int p_V\,dA}.

The denominator is always larger than :math:`M` because :math:`\int p_V < 0`
for the unit squeeze, so the update is unconditionally defined. The final
pressure is the exact superposition :math:`p^{n+1} = p_0 + V^{n+1} p_V`; no
third solve is needed.

**Prescribed kinematics** fixes :math:`V^{n+1}` and solves the single system
:eq:`linear-system`.

Warm starts and residuals
-------------------------

`SimulationState.p_sq` stores :math:`p_V`; the previous base pressure is
recovered as :math:`p - V p_V` so the base solve is not polluted by the
squeeze mode. The reported residual is

.. math::

   r = \frac{\lVert b - A p \rVert}{\lVert b \rVert}.

Solvers
-------

:eq:`linear-system` is solved by conjugate gradients preconditioned by a
geometric multigrid V-cycle. The preconditioner only changes the convergence
rate, never the converged solution; the iteration counts are recorded when
`--count_iterations` is enabled.
