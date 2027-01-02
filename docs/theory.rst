Theory
======

Equation
--------

The number density :math:`u(x, t)` is the number of particles per unit of the internal coordinate :math:`x`
and of volume of the system. In a well-mixed system, it changes according to

.. math::

   \frac{\partial u}{\partial t} = -\frac{\partial (g u)}{\partial x}
   + \dot u_\mathrm{agg} + \dot u_\mathrm{break} + s
   + \frac{q_\mathrm{in} u_\mathrm{in} - q_\mathrm{out} u}{V} - \frac{u}{V} \frac{dV}{dt}

where :math:`g` is the growth rate, :math:`s` the source, :math:`V` the volume of the system, and
:math:`q` the flow rates. All of them can depend on :math:`t` and on the variables of the environment
:math:`y`, with :math:`dy/dt = f(t, u, y)`.

The equation is integrated over each cell of the grid. The unknowns are the averages :math:`u_i` of the
number density over the cells, with centers :math:`x_i` and widths :math:`\Delta x_i`. The result is a
system of ordinary differential equations.

The moment of order :math:`k` is :math:`M_k = \sum_i u_i \, \Delta x_i \, x_i^k`.

Aggregation and breakage
------------------------

Two particles :math:`x'` and :math:`x''` form a particle :math:`x`, with
:math:`x^m = x'^m + x''^m`. The conserved moment :math:`m` is 1 if :math:`x` is a volume or a mass, and
3 if it is a diameter. For :math:`m = 1`,

.. math::

   \dot u_\mathrm{agg} = \frac{1}{2} \int_0^x a(x - x', x') \, u(x - x') \, u(x') \, dx'
   - u(x) \int_0^\infty a(x, x') \, u(x') \, dx'

.. math::

   \dot u_\mathrm{break} = \int_x^\infty d(x, x') \, b(x') \, u(x') \, dx' - b(x) \, u(x)

where :math:`a` is the aggregation frequency, :math:`b` the breakage frequency, and :math:`d(x, x')` the
number density of the fragments of a particle :math:`x'`. With this definition, the integral of
:math:`d` is the number of fragments, and

.. math::

   \int_0^{x'} x^m \, d(x, x') \, dx = x'^m

Both are solved by the fixed pivot method of Kumar and Ramkrishna (:doi:`10.1016/0009-2509(96)88489-2`):

- All particles of a cell are taken to be at its center, the *pivot*.
- A new particle between two pivots is distributed over both, such that the number of particles and the
  moment :math:`m` are conserved, to rounding.
- Between a limit of the grid and the nearest pivot, only the moment :math:`m` can be conserved. Outside
  the grid, particles are discarded or moved to the nearest cell, as chosen by the user.
- The integrals over the fragments use Gauss-Legendre quadrature. Small errors of the volume of the fragments
  are corrected; if they are larger than 5%, the distribution is considered wrong.

**Limitations.** The error is of second order in the size of the cells. On coarse grids, the method
overestimates the number of large particles formed by aggregation. With the product frequency, a particle
of infinite size appears after a finite time (gelation), and mass leaves any grid from then on.

Growth and nucleation
---------------------

Growth is solved by a finite volume method:

.. math::

   \frac{du_i}{dt} = -\frac{(g u)_{i+1/2} - (g u)_{i-1/2}}{\Delta x_i}

The flux at each edge has the density of the side from which the particles come. This density is
reconstructed from the cell averages by a weighted essentially non-oscillatory (WENO) method
(:doi:`10.1007/BFb0096355`), which combines several polynomials and avoids those that cross a
discontinuity.

- The order is 5 for smooth distributions on uniform grids. It decreases to 3 on irregular grids. It can
  also be reduced by the user.
- Next to the limits of the grid, only polynomials inside the grid are used, with a limiter that prevents
  oscillations.
- The nucleation rate :math:`B(t, y)` is a flux into the first cell. Otherwise, no particles enter through
  the limits of the grid. Those that reach a limit leave, or stay in the nearest cell.

**Limitations.** Peaks of only a few cells can have overshoots of 1% to 4%. Discontinuities are smeared
over some cells.

Source and flow
---------------

The source and the density of the inflow are averaged over each cell by Gauss-Legendre quadrature with 5
points. By default, :math:`dV/dt = q_\mathrm{in} - q_\mathrm{out}`; then the outflow has no effect on the
number density.

Two internal coordinates
------------------------

With two internal coordinates, the number density :math:`u(x_1, x_2, t)` is the number of particles per unit of both, and of
volume of the system:

.. math::

   \frac{\partial u}{\partial t} = -\frac{\partial (g_1 u)}{\partial x_1} -\frac{\partial (g_2 u)}{\partial x_2}
   + \dot u_\mathrm{agg} + \dot u_\mathrm{break} + s
   + \frac{q_\mathrm{in} u_\mathrm{in} - q_\mathrm{out} u}{V} - \frac{u}{V} \frac{dV}{dt}

The cells are rectangles, and the unknowns are the averages :math:`u_{i,j}` over them.

**Aggregation and breakage** conserve a moment of each coordinate, :math:`x_1^{m_1}` and :math:`x_2^{m_2}`. Both coordinates are
therefore amounts, such as the masses of two components; the composition cannot be a coordinate. For
:math:`m_1 = m_2 = 1`,

.. math::

   \dot u_\mathrm{agg} = {} & \frac{1}{2} \int_0^{x_1} \int_0^{x_2} a(x_1 - x_1', x_2 - x_2', x_1', x_2') \,
   u(x_1 - x_1', x_2 - x_2') \, u(x_1', x_2') \, dx_2' \, dx_1' \\
   & - u(x_1, x_2) \int_0^\infty \int_0^\infty a(x_1, x_2, x_1', x_2') \, u(x_1', x_2') \, dx_2' \, dx_1'

.. math::

   \dot u_\mathrm{break} = \int_{x_1}^\infty \int_{x_2}^\infty d(x_1, x_2, x_1', x_2') \, b(x_1', x_2') \,
   u(x_1', x_2') \, dx_2' \, dx_1' - b(x_1, x_2) \, u(x_1, x_2)

The method is the extended fixed pivot method of Vale and McKenna (:doi:`10.1021/ie050179s`):

- A new particle is distributed over the four nearest pivots, such that the number of particles, both amounts and
  their product are conserved.
- Between the last pivots and the end of the grid, a particle is replaced by a larger number of particles with the same
  composition, as large as the last pivots allow. Both amounts are conserved, but not the number.
- Fragments between the start of the grid and the first pivots are replaced by particles with their average composition at the first
  pivots, which conserves both amounts.
- The first pivots can be at 0 instead of at the centers of the cells. They represent particles without that component, so pure
  particles stay pure. The pivot :math:`(0, 0)` has no mass, and its particles neither aggregate nor break.

**Growth** uses the method for one coordinate along each row and column of cells. The fluxes of all of them are computed for the
same time, without splitting. The growth rates are averaged over each edge.

**Limitations.**

- The error of aggregation and breakage is of second order, as for one coordinate, but fewer cells are possible. The time and the memory
  of aggregation are proportional to the square of the total number of cells: 10 MB for 40x40 cells, and 160 MB for 80x80.
- Growth has order 5 only if :math:`g_1` depends on :math:`x_1` only, and :math:`g_2` on :math:`x_2` only. Otherwise the order is
  2 on fine grids. With less than about 50 cells per coordinate, the additional error is small.
- Growth spreads the particles of a cell over it, also in the cells with pivots at 0, so it cannot keep particles exactly pure.
- Nuclei can form a line that is much narrower than the cells. If the widths of adjacent cells then differ by a factor of 1.7,
  order 5 amplifies rounding errors, and 10% of the particles are in wrong cells. Use factors below 1.5, or order 3.

Jacobian
--------

The Jacobian has the derivatives :math:`\partial \dot u_i / \partial u_j` and is computed without finite differences.
Aggregation is quadratic in :math:`u`, and breakage and flow are linear, so their derivatives are simple.
Those of growth are computed by automatic differentiation of the WENO method.

For two coordinates, the matrix is sparse. With aggregation, however, almost all derivatives are different from 0. The implicit
method then uses an approximation that has only the death of particles by aggregation. This does not change the solution, only the
number of iterations.

Integration in time
-------------------

The standalone mode uses the solvers of `diffsol <https://github.com/martinjrobins/diffsol>`_: an implicit method of
variable order (BDF), and an explicit Runge-Kutta method of order 5 (Tsitouras). Both choose their
steps according to the tolerances.

What leaves the grid is integrated together with :math:`u`. The balances of the conserved moment, or of the
number of particles for growth, are therefore exact to rounding. There is one exception: for two coordinates, aggregation with the
implicit method conserves both amounts only within the tolerance, because of the approximate Jacobian. For a relative tolerance of
1e-6, the error is between 1e-9 and 1e-8.
