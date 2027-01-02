User guide
==========

.. currentmodule:: pbelib

A calculation has three steps: create a grid, define the terms of the equation, and solve it or use
its right-hand side.

>>> import numpy as np
>>> import pbelib

Grid and number density
-----------------------

The domain of the internal coordinate `x` (volume, diameter, ...) is divided into cells. Choose the
grid according to the problem:

=========================  ==============================================================
`Grid1.linear`             Growth. The method is most accurate for cells of equal width
`Grid1.logarithmic`        Aggregation and breakage, where sizes differ by orders of magnitude
`Grid1.geometric`          The same, for grids that begin at 0
`Grid1.bilinear`           Two linear parts, to have small cells where they are needed
``Grid1(edges)``           Any other grid
=========================  ==============================================================

>>> grid = pbelib.Grid1.logarithmic(1e-4, 100, 100)

The state `u` has the *average number density* over each cell. `Grid1.cell_averages` computes it from
a function, and `Grid1.moment` gives the moments, such as the number of particles (order 0) or, if `x`
is a volume, their total volume (order 1):

>>> u0 = grid.cell_averages(lambda x: np.exp(-x))
>>> print(f"{grid.moment(u0, 0):.3f}")
1.000

If the initial distribution has discontinuities, use a grid with edges there.

Terms
-----

Each term is an object that is given to `Pbe1`:

>>> aggregation = pbelib.Aggregation(pbelib.kernels.sum(0.5))
>>> breakage = pbelib.Breakage(lambda x, t, y: 0.1 * x, pbelib.Daughters.uniform())
>>> pbe = pbelib.Pbe1(grid, aggregation=aggregation, breakage=breakage)

The other terms are `Growth` (with nucleation), `Source` and `Flow`. A list of terms of the same type
is also accepted, except for `Flow`; their rates are added.

If `x` is a diameter, set ``moment=3`` in aggregation and breakage. This is the order of the moment that
these processes conserve.

Functions
^^^^^^^^^

The frequencies and rates can depend on `x`, on the time `t`, and on a vector `y` of variables of the
environment, such as concentrations or temperature. They can be given in three forms:

- a number, if they are constant;
- a function of ``(x, t, y)``, or ``(x, xp, t, y)`` for the aggregation frequency;
- `Invariant` with a function of ``x``, or ``(x, xp)``, if they do not depend on `t` or `y`. It is
  evaluated only once, when the equation is created, which is faster. This matters most for the distribution
  of fragments.

The functions must be *vectorized*: `x` is an array, and the result must be an array with the same shape,
or a number. Use the functions of NumPy, and :func:`numpy.where` instead of ``if``:

>>> def frequency(x, xp, t, y):
...     return np.where(x + xp < 10, y[0] * (x + xp), 0)
>>> aggregation = pbelib.Aggregation(frequency)

The frequencies of `pbelib.kernels` are faster still, because they do not call Python.

Fragments
^^^^^^^^^

The fragments of breakage can be defined in two ways.

`Daughters` uses the fraction `z` of the volume of the original particle, so it does not depend on
whether `x` is a volume or a diameter:

>>> halves = pbelib.Daughters.equal(2)
>>> erosion = pbelib.Daughters.discrete([(0.01, 1), (0.99, 1)])
>>> parabolic = pbelib.Daughters.self_similar(lambda z: 12 * z * (1 - z))

Alternatively, give the number density `d(x, xp)` of the fragments `x` of a particle `xp`:

>>> uniform = pbelib.Invariant(lambda x, xp: 2 / xp)
>>> pbe = pbelib.Pbe1(grid, breakage=pbelib.Breakage(1.0, uniform))

In both cases, the fragments must have the same total volume as the original particle. If the
difference is larger than 5%, or if a distribution that does not depend on `t` or `y` is negative, there is an
error:

>>> wrong = pbelib.Invariant(lambda x, xp: 1 / xp)
>>> pbelib.Pbe1(grid, breakage=pbelib.Breakage(1.0, wrong))
Traceback (most recent call last):
    ...
ValueError: ...

Particles outside the grid
^^^^^^^^^^^^^^^^^^^^^^^^^^

Aggregation can form particles that are larger than the grid, breakage can form smaller ones, and growth
can move particles through both limits. By default, they leave the domain. The solution reports how much
was lost, see `Losses`. If it is not negligible, use a larger grid. With ``out_of_domain="move"``, the
particles are kept in the nearest cell instead.

Standalone mode
---------------

>>> pbe = pbelib.Pbe1(grid, aggregation=pbelib.Aggregation(pbelib.kernels.constant(1.0)))
>>> solution = pbe.solve((0, 10), u0, t_eval=[0, 1, 10])
>>> solution.u.shape
(3, 100)
>>> print(solution.moment(0).round(3))
[1.    0.667 0.167]
>>> print(f"{solution.losses.moment[-1]:.0e}")
2e-06

Without `t_eval`, the solution has all steps of the solver.

Variables of the environment
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Their initial values are `y0`. They are constant, unless `dydt` gives their derivatives, which can depend on
`u`. Here, growing particles consume a solute, and the integration stops when half of it is gone:

>>> grid = pbelib.Grid1.linear(0, 10, 100)
>>> u0 = grid.cell_averages(lambda x: x * np.exp(-2 * x))
>>> pbe = pbelib.Pbe1(grid, growth=pbelib.Growth(lambda x, t, y: y[0]))
>>> solution = pbe.solve(
...     (0, 10),
...     u0,
...     y0=[1.0],
...     dydt=lambda t, u, y: -y * grid.moment(u, 0),
...     stop=lambda t, u, y: y[0] - 0.5,
... )
>>> solution.stop_reason
'condition'
>>> print(f"{solution.t[-1]:.2f}, {solution.y[-1, 0]:.2f}")
2.77, 0.50

The function `stop` must return a number that changes sign, not a Boolean: ``t - 5`` instead of ``t > 5``.
It can be 0 at the beginning. As long as it stays 0, the integration continues.

The functions can also call the methods of the same equation. For example, ``pbe.rhs(t, u, y)`` in `dydt`
gives the rate at which the particles take up material, including all terms.

Due to the errors of the integration, a concentration that goes to 0 can become slightly negative. Negative
nucleation rates and frequencies are therefore taken as 0. If another function is not defined for negative
values, for example a fractional power, use :func:`numpy.maximum`.

If the volume of the system changes, it is usually one of these variables, and is also given to `Flow`.

Sudden changes
^^^^^^^^^^^^^^

The solver chooses its steps according to how fast the solution changes, so it can step over an event that is
short compared with the whole time, without an error. `t_eval` does not prevent this, because it does not
change the steps. If a rate is switched on or off at known times, divide the integration there. A variable of
the environment can be the switch:

>>> switched = pbelib.Pbe1(grid, source=pbelib.Source(lambda x, t, y: y[0] * np.exp(-x)))
>>> u = grid.cell_averages(lambda x: np.exp(-x))
>>> for tspan, active in [((0, 50), 0), ((50, 51), 1), ((51, 100), 0)]:
...     u = switched.solve(tspan, u, y0=active).u[-1]
>>> print(f"{grid.moment(u, 0):.2f}")
2.00

The losses in each `Solution` are those of its part.

Choice of the method
^^^^^^^^^^^^^^^^^^^^

- ``method="bdf"`` (default) works for all problems, also for stiff ones, where some cells change much faster
  than the whole distribution. This is common for growth on grids with very small cells, and for fast
  breakage of large particles.
- ``method="tsit45"`` is often several times faster if the problem is not stiff, which is usual for
  aggregation, and for growth on linear grids. For stiff problems, it needs very many steps.

If in doubt, try both, and compare ``solution.statistics`` and the time they take. See also the
:doc:`/benchmarks`.

Embedded mode
-------------

`Pbe1.rhs` and `Pbe1.jacobian` have the arguments that the solvers of SciPy expect:

>>> from scipy.integrate import solve_ivp
>>> pbe = pbelib.Pbe1(grid, growth=pbelib.Growth(1.0))
>>> result = solve_ivp(pbe.rhs, (0, 1), u0, method="BDF", jac=pbe.jacobian)
>>> result.success
True

If there are variables of the environment, put them after `u` in the state, and separate them in the function:

>>> n = grid.ncells
>>> pbe = pbelib.Pbe1(grid, growth=pbelib.Growth(lambda x, t, y: y[0]))
>>> def rhs(t, state):
...     u, y = state[:n], state[n:]
...     return np.concatenate([pbe.rhs(t, u, y), -y * grid.moment(u, 0)])
>>> result = solve_ivp(rhs, (0, 1), np.append(u0, 1.0), method="LSODA")

Steady states can be found directly, by solving ``rhs = 0``, see :doc:`/gallery/crystallizer`.

Two internal coordinates
------------------------

Some particles need two properties, such as the masses of two components, or the length and the width of a crystal. The classes for this
have the suffix 2, and are used in the same way. A `Grid2` has one grid for each coordinate:

>>> axis = pbelib.Grid1.geometric(0, 50, 1.3, 20)
>>> grid = pbelib.Grid2(axis, axis)
>>> u0 = grid.cell_averages(lambda x1, x2: np.exp(-x1 - x2))
>>> u0.shape
(20, 20)

The element ``u[i, j]`` is for the cell `i` of `x1` and `j` of `x2`. A moment has one order for each coordinate: ``(0, 0)`` is the number of
particles, and ``(1, 0)`` the total amount of `x1`. `Grid2.marginal` gives the distribution of one coordinate.

Terms and solution
^^^^^^^^^^^^^^^^^^

The functions receive both coordinates, ``(x1, x2, t, y)``, and for two particles ``(x1, x2, xp1, xp2, t, y)``:

>>> halves = pbelib.Daughters2.same_composition(pbelib.Daughters.equal(2))
>>> pbe = pbelib.Pbe2(
...     grid,
...     aggregation=pbelib.Aggregation2(lambda x1, x2, xp1, xp2, t, y: y[0]),
...     breakage=pbelib.Breakage2(lambda x1, x2, t, y: 0.1 * (x1 + x2), halves),
... )
>>> solution = pbe.solve((0, 1), u0, y0=[1.0], t_eval=[0, 1])
>>> solution.u.shape
(2, 20, 20)
>>> mass = solution.moment((1, 0)) + solution.losses.moments[:, 0]
>>> print(f"{mass[1] / mass[0]:.6f}")
1.000000

- **Aggregation and breakage** conserve both coordinates, so these must be amounts that add up. Use the masses of two
  components, not the mass and the composition. Other conserved moments are possible with ``moments=(m1, m2)``.
- **Aggregation frequencies:** `kernels.total` applies any frequency for one coordinate to ``x1 + x2``, and
  `kernels.sticking` multiplies it by a probability that depends on the compositions.
- **Fragments:** `Daughters2.same_composition` uses the definitions of `Daughters`. `Daughters2.discrete` has a list
  of ``(z1, z2, number)``, which can also separate the components. A density ``d(x1, x2, xp1, xp2)`` is the most general form, but the
  slowest. Make it `Invariant` if possible; otherwise it is evaluated again for each time.
- **Growth:** `Growth2` has one rate for each coordinate. Nuclei enter the first cell of both.

Pure particles
^^^^^^^^^^^^^^

Particles with only one of two components are at the limit of the domain. With ``pivots_at_start``, the first cells of a coordinate
represent particles that have exactly nothing of it. Begin with a small cell, and continue with a logarithmic grid:

>>> axis = pbelib.Grid1([0, *pbelib.Grid1.logarithmic(1e-2, 50, 20).edges])
>>> grid = pbelib.Grid2(axis, axis, pivots_at_start=(True, True))
>>> u0 = grid.pure_averages("x1", lambda a: np.exp(-a))
>>> u0 += grid.pure_averages("x2", lambda b: np.exp(-b))
>>> u0[0, 0] = 0

The cell ``[0, 0]`` would have particles without any mass. They do not aggregate or break, but they are counted, so it is better to
remove them. See :doc:`/gallery/two_components` for a complete example.

Number of cells and method
^^^^^^^^^^^^^^^^^^^^^^^^^^

- The time of aggregation is proportional to the square of the total number of cells. With 40x40 cells, a solution takes about one second;
  with 80x80, more than 10 times longer. Start with 20x20 cells.
- ``Pbe2(..., threads=4)`` uses several cores of the processor for aggregation. The results are the same. Do not use it if you already
  solve many equations at the same time.
- For aggregation, and for growth on grids with equal cells, try ``method="tsit45"``. It also conserves the amounts to rounding, whereas the
  default method conserves them within the tolerance.
- Growth on logarithmic grids with very small cells needs many steps. Use larger cells, or ``order=1``, which is less accurate but
  much faster.
- If there is nucleation, the widths of adjacent cells should differ by less than a factor of 1.5.

Other solvers
^^^^^^^^^^^^^

`Pbe2.rhs` also accepts a vector, as the solvers of SciPy need, and then returns a vector. The Jacobians are sparse matrices, and need
SciPy, which is not installed with pbelib. With aggregation, use `Pbe2.approximate_jacobian`, because the exact one has almost no
zeros:

>>> pbe = pbelib.Pbe2(grid, aggregation=pbelib.Aggregation2(1.0))
>>> result = solve_ivp(
...     pbe.rhs, (0, 1), u0.ravel(), method="BDF", jac=pbe.approximate_jacobian
... )
>>> u = result.y[:, -1].reshape(grid.shape)
>>> print(f"{grid.moment(u, (1, 0)) / grid.moment(u0, (1, 0)):.4f}")
1.0000

Accuracy
--------

There are two independent errors, and the largest one decides:

- that of the integration in time, controlled by `rtol`, `atol_u` and `atol_y`;
- that of the grid, which is usually larger. To estimate it, repeat the calculation with twice as many
  cells. The :doc:`/benchmarks` show typical values.

The limits of the methods are described in :doc:`/theory`.
