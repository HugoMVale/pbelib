"""Population balance equation with two internal coordinates, and its solution."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from pbelib import _core
from pbelib._functions import FloatArray, environment, state
from pbelib._grid2 import Grid2
from pbelib._solver import (
    Condition,
    Derivatives,
    Method,
    Pool,
    Statistics,
    StopReason,
    native_flow,
    native_terms,
    solution_data,
    solve_arguments,
)
from pbelib._terms2 import Aggregation2, Breakage2, Flow2, Growth2, Source2

if TYPE_CHECKING:
    from scipy.sparse import csc_array


class Losses2(NamedTuple):
    """What leaves the domain of a `Grid2`, per unit of volume of the system.

    The values are rates in `Pbe2.losses`, and totals since the initial time in
    `Solution2`. They are not reduced by outflow. Each array has two values, for `x1` and
    `x2`. In `Solution2`, its shape is ``(len(t), 2)``.
    """

    moments: FloatArray
    """Conserved moments of particles formed outside the grid (aggregation, breakage)."""
    lower: FloatArray
    """Number of particles that reach the lower limits of the grid by negative growth."""
    upper: FloatArray
    """Number of particles that reach the upper limits of the grid by growth."""

    @classmethod
    def _from_values(cls, values: FloatArray) -> "Losses2":
        """Divide the last dimension, which has the values of the native module."""
        return cls(values[..., 0:2], values[..., 2:4], values[..., 4:6])


@dataclass(frozen=True, eq=False)
class Solution2:
    """Solution of `Pbe2.solve`.

    Attributes
    ----------
    grid : Grid2
        Grid of the internal coordinates.
    t : ndarray
        Times. If the integration was stopped by a condition, the last one is the time
        when that happened.
    u : ndarray, shape (len(t), n1, n2)
        Cell averages of the number density, for each time.
    y : ndarray, shape (len(t), ny)
        Environment variables, for each time.
    losses : Losses2
        What has left the domain of the grid since the initial time, for each time.
    stop_reason : {'completed', 'condition'}
        Whether the final time was reached, or the function `stop` changed sign.
    statistics : Statistics
        Work done by the solver.
    """

    grid: Grid2
    t: FloatArray
    u: FloatArray
    y: FloatArray
    losses: Losses2
    stop_reason: StopReason
    statistics: Statistics

    def moment(self, orders: tuple[float, float]) -> FloatArray:
        """Moment of the number density for each time, see `Grid2.moment`.

        Parameters
        ----------
        orders : tuple of float
            Order for each coordinate.

        Returns
        -------
        ndarray
            Moments.
        """
        return np.array([self.grid.moment(u, orders) for u in self.u])


class Pbe2:
    """Population balance equation with two internal coordinates, `x1` and `x2`.

    The state `u` has the averages of the number density over each cell of the grid, with
    the shape ``(n1, n2)``. All terms can depend on the time `t` and on a vector `y` of
    environment variables, such as concentrations.

    There are two ways to use it, as for `Pbe1`. Embedded: `rhs` and `jacobian` give the
    right-hand side and its derivatives, for any ODE or nonlinear solver. Standalone:
    `solve` integrates the equation.

    Parameters
    ----------
    grid : Grid2
        Grid of the internal coordinates.
    aggregation : Aggregation2 or sequence of Aggregation2, optional
        Aggregation. The rates of several terms are added.
    breakage : Breakage2 or sequence of Breakage2, optional
        Breakage. It must conserve the same moments as aggregation.
    growth : Growth2 or sequence of Growth2, optional
        Growth, and nucleation at the lower limits of the grid.
    source : Source2 or sequence of Source2, optional
        Source of particles.
    flow : Flow2, optional
        Inflow, outflow and change of volume.
    threads : int, default 1
        Number of threads for aggregation, which needs most of the time. With 40x40 cells
        or more, it is about 4 times faster with 6 threads on 6 cores. The results do not
        depend on this number. More threads than cores are not useful, and neither are
        several threads if many equations are solved at the same time. Functions are
        always evaluated by one thread.

    Notes
    -----
    The functions of the terms receive arrays with the values of each internal coordinate,
    all with the same shape, which is not that of the grid. They must return an array with
    this shape, or a number. They are evaluated only if `t` or `y` changes, and only once
    if they are `Invariant`. Their exceptions are not changed.

    Examples
    --------
    Aggregation of particles with two components, with both modes:

    >>> import numpy as np
    >>> import pbelib
    >>> from pbelib import kernels
    >>> axis = pbelib.Grid1.geometric(0, 50, 1.3, 20)
    >>> grid = pbelib.Grid2(axis, axis)
    >>> u0 = grid.cell_averages(lambda x1, x2: np.exp(-x1 - x2))
    >>> aggregation = pbelib.Aggregation2(kernels.total(kernels.constant(1)))
    >>> pbe = pbelib.Pbe2(grid, aggregation=aggregation)
    >>> solution = pbe.solve((0, 2), u0, method="tsit45")
    >>> print(f"{solution.moment((0, 0))[-1]:.2f}")
    0.50
    >>> from scipy.integrate import solve_ivp
    >>> result = solve_ivp(pbe.rhs, (0, 2), u0.ravel())
    >>> print(f"{grid.moment(result.y[:, -1], (0, 0)):.2f}")
    0.50
    """

    def __init__(
        self,
        grid: Grid2,
        *,
        aggregation: Aggregation2 | Sequence[Aggregation2] | None = None,
        breakage: Breakage2 | Sequence[Breakage2] | None = None,
        growth: Growth2 | Sequence[Growth2] | None = None,
        source: Source2 | Sequence[Source2] | None = None,
        flow: Flow2 | None = None,
        threads: int = 1,
    ):
        if not isinstance(grid, Grid2):
            raise TypeError(f"expected Grid2, not {type(grid).__name__}")
        self._grid = grid
        definition = (
            grid._native,
            native_terms(aggregation, Aggregation2),
            native_terms(breakage, Breakage2),
            native_terms(growth, Growth2),
            native_terms(source, Source2),
            native_flow(flow, Flow2),
            threads,
        )
        self._pool = Pool(lambda: _core.Pbe2(*definition))

    @property
    def grid(self) -> Grid2:
        """Grid of the internal coordinates."""
        return self._grid

    def rhs(self, t: float, u: ArrayLike, y: ArrayLike | None = None) -> FloatArray:
        """Compute the right-hand side of the equation, ``du/dt``.

        Parameters
        ----------
        t : float
            Time.
        u : array_like
            Cell averages of the number density, with the shape of the grid, or as a
            vector.
        y : array_like, optional
            Environment variables.

        Returns
        -------
        ndarray
            Rate of change of `u`, with the shape of `u`.
        """
        vector = state("u", u, self._grid.shape)
        with self._pool.use() as core:
            return core.rhs(t, vector, environment(y)).reshape(np.shape(u))

    def jacobian(self, t: float, u: ArrayLike, y: ArrayLike | None = None) -> "csc_array":
        """Compute the Jacobian matrix of the right-hand side with respect to `u`.

        The derivatives are exact, without finite differences. This function needs SciPy.

        With aggregation, almost all elements of the matrix are different from 0, so it
        needs much memory and time: 660 MB for 80x80 cells. For implicit solvers,
        `approximate_jacobian` is better.

        Parameters
        ----------
        t : float
            Time.
        u : array_like
            Cell averages of the number density, with the shape of the grid, or as a
            vector.
        y : array_like, optional
            Environment variables.

        Returns
        -------
        scipy.sparse.csc_array, shape (ncells, ncells)
            The element ``[i, j]`` is the derivative of ``rhs(t, u.ravel(), y)[i]`` with
            respect to ``u.ravel()[j]``.
        """
        return self._jacobian(t, u, y, approximate=False)

    def approximate_jacobian(
        self, t: float, u: ArrayLike, y: ArrayLike | None = None
    ) -> "csc_array":
        """Compute an approximation of `jacobian` that is always sparse.

        It is exact, except for aggregation, where only the death of particles is
        included. Implicit solvers obtain the same solution with it, because it only
        changes the convergence of their iterations. `solve` uses it too. This function
        needs SciPy.

        Parameters
        ----------
        t : float
            Time.
        u : array_like
            Cell averages of the number density, with the shape of the grid, or as a
            vector.
        y : array_like, optional
            Environment variables.

        Returns
        -------
        scipy.sparse.csc_array, shape (ncells, ncells)
            Matrix with the order of `jacobian`.

        Examples
        --------
        >>> import numpy as np
        >>> import pbelib
        >>> from scipy.integrate import solve_ivp
        >>> axis = pbelib.Grid1.logarithmic(1e-3, 20, 15)
        >>> grid = pbelib.Grid2(axis, axis)
        >>> u0 = grid.cell_averages(lambda x1, x2: np.exp(-x1 - x2))
        >>> halves = pbelib.Daughters2.same_composition(pbelib.Daughters.equal(2))
        >>> pbe = pbelib.Pbe2(
        ...     grid,
        ...     aggregation=pbelib.Aggregation2(1.0),
        ...     breakage=pbelib.Breakage2(lambda x1, x2, t, y: x1 + x2, halves),
        ... )
        >>> result = solve_ivp(
        ...     pbe.rhs, (0, 1), u0.ravel(), method="BDF", jac=pbe.approximate_jacobian
        ... )
        >>> result.success
        True
        """
        return self._jacobian(t, u, y, approximate=True)

    def _jacobian(self, t, u, y, *, approximate: bool) -> "csc_array":
        # SciPy is only needed here
        from scipy.sparse import csc_array

        vector = state("u", u, self._grid.shape)
        with self._pool.use() as core:
            matrix = core.jacobian(t, vector, environment(y), approximate)
        return csc_array(matrix, shape=(self._grid.ncells, self._grid.ncells))

    def losses(self, t: float, u: ArrayLike, y: ArrayLike | None = None) -> Losses2:
        """Compute the rates at which particles leave the domain of the grid.

        Parameters
        ----------
        t : float
            Time.
        u : array_like
            Cell averages of the number density, with the shape of the grid, or as a
            vector.
        y : array_like, optional
            Environment variables.

        Returns
        -------
        Losses2
            Rates.
        """
        vector = state("u", u, self._grid.shape)
        with self._pool.use() as core:
            return Losses2._from_values(np.array(core.losses(t, vector, environment(y))))

    def solve(
        self,
        tspan: tuple[float, float],
        u0: ArrayLike,
        *,
        y0: ArrayLike | None = None,
        dydt: Derivatives | None = None,
        t_eval: ArrayLike | None = None,
        stop: Condition | None = None,
        method: Method = "bdf",
        rtol: float = 1e-6,
        atol_u: float | None = None,
        atol_y: ArrayLike | None = None,
        max_steps: int = 100_000,
    ) -> Solution2:
        """Integrate the equation in time.

        Parameters
        ----------
        tspan : tuple of float
            Initial and final time. The solver can step over short events, such as a
            source that is active only for a small part of this time. Divide the
            integration at such times.
        u0 : array_like
            Initial cell averages of the number density, see `Grid2.cell_averages`.
        y0 : array_like, optional
            Initial values of the environment variables. They are constant without `dydt`.
        dydt : callable, optional
            Function ``f(t, u, y)`` for the derivatives of the environment variables. It
            receives `u` with the shape of the grid.
        t_eval : array_like, optional
            Times for which the solution is stored, strictly increasing. By default, the
            initial time and all steps of the solver.
        stop : callable, optional
            Function ``f(t, u, y)`` that stops the integration when it changes sign. It
            receives `u` with the shape of the grid. The
            sign is checked after each step; if it changes twice in one step, this is not
            noticed. The function can be 0 at the initial time, and as long as it stays 0,
            the integration continues. Afterwards, reaching 0 also counts as a change of
            sign. Return a number, not a Boolean: ``t - 5`` instead of ``t > 5``.
        method : {'bdf', 'tsit45'}
            Implicit method of variable order with sparse matrices, suitable for all
            problems, or explicit Runge-Kutta method of order 5. The latter is several
            times faster for growth on grids with equal cells, and about as fast for
            aggregation. With 'tsit45', aggregation conserves both moments to rounding,
            and with 'bdf' only within the tolerance.
        rtol : float, default 1e-6
            Relative tolerance, for `u` and `y`.
        atol_u : float, optional
            Absolute tolerance for `u`. By default, there is a different value for each
            cell. It is the density for which the number of particles in the cell, and the
            moments of order 1, 2 and 3 of each coordinate, are a fraction ``rtol/1000``
            of the initial total. If there are no particles at the initial time, their
            rates of formation are used instead; if these are zero too, a value must be
            given.
        atol_y : array_like, optional
            Absolute tolerance for each element of `y`. By default, a fraction
            ``rtol/1000`` of the initial value. If that is 0, the change with the initial
            derivative is used instead, or 1 if that is 0 too.
        max_steps : int, default 100000
            Maximum number of steps, at least 1. More are an error.

        Returns
        -------
        Solution2
            Solution.

        Raises
        ------
        IntegrationError
            If the solver cannot continue, or the maximum number of steps is reached.
        ValueError
            If an argument is not valid, or the result of a function is not finite.
        TypeError
            If `stop` returns a Boolean.

        Examples
        --------
        The growth rates are proportional to the concentration ``y[0]``, which decreases
        as particles grow. The integration stops when it is 0.5:

        >>> import numpy as np
        >>> import pbelib
        >>> x1, x2 = pbelib.Grid1.linear(0, 8, 40), pbelib.Grid1.linear(0, 5, 25)
        >>> grid = pbelib.Grid2(x1, x2)
        >>> u0 = grid.cell_averages(lambda x1, x2: 6 * x1 * x2 * np.exp(-2 * x1 - 2 * x2))
        >>> def rate(x1, x2, t, y):
        ...     return y[0]
        >>> pbe = pbelib.Pbe2(grid, growth=pbelib.Growth2(rate, rate))
        >>> solution = pbe.solve(
        ...     (0, 10),
        ...     u0,
        ...     y0=[1.0],
        ...     dydt=lambda t, u, y: -y * grid.moment(u, (0, 0)),
        ...     stop=lambda t, u, y: y[0] - 0.5,
        ... )
        >>> print(f"{solution.t[-1]:.2f}")
        1.85
        """
        shape = self._grid.shape
        arguments = solve_arguments(
            shape,
            tspan,
            state("u0", u0, shape),
            y0=y0,
            dydt=dydt,
            t_eval=t_eval,
            stop=stop,
            method=method,
            rtol=rtol,
            atol_u=atol_u,
            atol_y=atol_y,
            max_steps=max_steps,
        )
        with self._pool.use() as core:
            data = solution_data(shape, 6, core.solve(arguments))
        return Solution2(
            grid=self._grid,
            t=data.t,
            u=data.u,
            y=data.y,
            losses=Losses2._from_values(data.losses),
            stop_reason=data.stop_reason,
            statistics=data.statistics,
        )

    def __repr__(self) -> str:
        return f"<Pbe2: shape={self._grid.shape}>"
