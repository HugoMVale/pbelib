"""Population balance equation and its solution."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from pbelib import _core
from pbelib._functions import FloatArray, environment, vector
from pbelib._grid import Grid1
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
from pbelib._terms import Aggregation, Breakage, Flow, Growth, Source


class Losses[T: (float, FloatArray)](NamedTuple):
    """What leaves the domain of the grid, per unit of volume of the system.

    The values are rates in `Pbe1.losses`, and totals since the initial time in
    `Solution`. They are not reduced by outflow.
    """

    moment: T
    """Conserved moment of particles formed outside the grid (aggregation, breakage)."""
    lower: T
    """Number of particles that reach the lower limit of the grid by negative growth."""
    upper: T
    """Number of particles that reach the upper limit of the grid by growth."""


@dataclass(frozen=True, eq=False)
class Solution:
    """Solution of `Pbe1.solve`.

    Attributes
    ----------
    grid : Grid1
        Grid of the internal coordinate.
    t : ndarray
        Times. If the integration was stopped by a condition, the last one is the time
        when that happened.
    u : ndarray, shape (len(t), ncells)
        Cell averages of the number density, for each time.
    y : ndarray, shape (len(t), ny)
        Environment variables, for each time.
    losses : Losses
        What has left the domain of the grid since the initial time, for each time.
    stop_reason : {'completed', 'condition'}
        Whether the final time was reached, or the function `stop` changed sign.
    statistics : Statistics
        Work done by the solver.
    """

    grid: Grid1
    t: FloatArray
    u: FloatArray
    y: FloatArray
    losses: Losses[FloatArray]
    stop_reason: StopReason
    statistics: Statistics

    def moment(self, order: float) -> FloatArray:
        """Moment of the number density for each time, see `Grid1.moment`.

        Parameters
        ----------
        order : float
            Order of the moment.

        Returns
        -------
        ndarray
            Moments.
        """
        return np.array([self.grid.moment(u, order) for u in self.u])


class Pbe1:
    """Population balance equation with one internal coordinate.

    The state `u` has the averages of the number density over each cell of the grid. All
    terms can depend on the time `t` and on a vector `y` of environment variables, such as
    concentrations.

    There are two ways to use it. Embedded: `rhs` and `jacobian` give the right-hand side
    and its derivatives, for any ODE or nonlinear solver. Standalone: `solve` integrates
    the equation.

    Parameters
    ----------
    grid : Grid1
        Grid of the internal coordinate.
    aggregation : Aggregation or sequence of Aggregation, optional
        Aggregation. The rates of several terms are added.
    breakage : Breakage or sequence of Breakage, optional
        Breakage. It must conserve the same moment as aggregation.
    growth : Growth or sequence of Growth, optional
        Growth, and nucleation at the lower limit of the grid.
    source : Source or sequence of Source, optional
        Source of particles.
    flow : Flow, optional
        Inflow, outflow and change of volume.

    Notes
    -----
    The functions of the terms receive arrays with all values of the internal coordinate,
    and must return an array with the same shape, or a number. They are evaluated only if
    `t` or `y` changes, and only once if they are `Invariant`. Their exceptions are not
    changed.

    Examples
    --------
    Breakage, with both modes:

    >>> import numpy as np
    >>> import pbelib
    >>> grid = pbelib.Grid1.logarithmic(1e-4, 50, 100)
    >>> u0 = grid.cell_averages(lambda x: np.exp(-x))
    >>> breakage = pbelib.Breakage(lambda x, t, y: x, pbelib.Daughters.uniform())
    >>> pbe = pbelib.Pbe1(grid, breakage=breakage)
    >>> solution = pbe.solve((0, 2), u0)
    >>> print(f"{solution.moment(0)[-1]:.2f}")
    3.00
    >>> from scipy.integrate import solve_ivp
    >>> result = solve_ivp(pbe.rhs, (0, 2), u0, method="LSODA")
    >>> print(f"{grid.moment(result.y[:, -1], 0):.2f}")
    3.00
    """

    def __init__(
        self,
        grid: Grid1,
        *,
        aggregation: Aggregation | Sequence[Aggregation] | None = None,
        breakage: Breakage | Sequence[Breakage] | None = None,
        growth: Growth | Sequence[Growth] | None = None,
        source: Source | Sequence[Source] | None = None,
        flow: Flow | None = None,
    ):
        if not isinstance(grid, Grid1):
            raise TypeError(f"expected Grid1, not {type(grid).__name__}")
        self._grid = grid
        definition = (
            grid._native,
            native_terms(aggregation, Aggregation),
            native_terms(breakage, Breakage),
            native_terms(growth, Growth),
            native_terms(source, Source),
            native_flow(flow, Flow),
        )
        self._pool = Pool(lambda: _core.Pbe1(*definition))

    @property
    def grid(self) -> Grid1:
        """Grid of the internal coordinate."""
        return self._grid

    def rhs(self, t: float, u: ArrayLike, y: ArrayLike | None = None) -> FloatArray:
        """Compute the right-hand side of the equation, ``du/dt``.

        Parameters
        ----------
        t : float
            Time.
        u : array_like
            Cell averages of the number density.
        y : array_like, optional
            Environment variables.

        Returns
        -------
        ndarray
            Rate of change of `u`.
        """
        with self._pool.use() as core:
            return core.rhs(t, vector("u", u), environment(y))

    def jacobian(self, t: float, u: ArrayLike, y: ArrayLike | None = None) -> FloatArray:
        """Compute the Jacobian matrix of the right-hand side with respect to `u`.

        The derivatives are exact, without finite differences.

        Parameters
        ----------
        t : float
            Time.
        u : array_like
            Cell averages of the number density.
        y : array_like, optional
            Environment variables.

        Returns
        -------
        ndarray, shape (ncells, ncells)
            The element ``[i, j]`` is the derivative of ``rhs[i]`` with respect to
            ``u[j]``.
        """
        with self._pool.use() as core:
            values = core.jacobian(t, vector("u", u), environment(y))
        return values.reshape(self._grid.ncells, -1)

    def losses(self, t: float, u: ArrayLike, y: ArrayLike | None = None) -> Losses[float]:
        """Compute the rates at which particles leave the domain of the grid.

        Parameters
        ----------
        t : float
            Time.
        u : array_like
            Cell averages of the number density.
        y : array_like, optional
            Environment variables.

        Returns
        -------
        Losses
            Rates.
        """
        with self._pool.use() as core:
            return Losses(*core.losses(t, vector("u", u), environment(y)))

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
    ) -> Solution:
        """Integrate the equation in time.

        Parameters
        ----------
        tspan : tuple of float
            Initial and final time. The solver can step over short events, such as a
            source that is active only for a small part of this time. Divide the
            integration at such times.
        u0 : array_like
            Initial cell averages of the number density, see `Grid1.cell_averages`.
        y0 : array_like, optional
            Initial values of the environment variables. They are constant without `dydt`.
        dydt : callable, optional
            Function ``f(t, u, y)`` for the derivatives of the environment variables.
        t_eval : array_like, optional
            Times for which the solution is stored, strictly increasing. By default, the
            initial time and all steps of the solver.
        stop : callable, optional
            Function ``f(t, u, y)`` that stops the integration when it changes sign. The
            sign is checked after each step; if it changes twice in one step, this is not
            noticed. The function can be 0 at the initial time, and as long as it stays 0,
            the integration continues. Afterwards, reaching 0 also counts as a change of
            sign. Return a number, not a Boolean: ``t - 5`` instead of ``t > 5``.
        method : {'bdf', 'tsit45'}
            Implicit method of variable order, suitable for all problems, or explicit
            Runge-Kutta method of order 5. The latter is several times faster if the
            problem is not stiff, which is usual for aggregation, and for growth on grids
            with equal cells.
        rtol : float, default 1e-6
            Relative tolerance, for `u` and `y`.
        atol_u : float, optional
            Absolute tolerance for `u`. By default, there is a different value for each
            cell. It is the density for which the number of particles in the cell, and the
            moments of order 1, 2 and 3, are a fraction ``rtol/1000`` of the initial
            total. If there are no particles at the initial time, their rates of formation
            are used instead; if these are zero too, a value must be given.
        atol_y : array_like, optional
            Absolute tolerance for each element of `y`. By default, a fraction
            ``rtol/1000`` of the initial value. If that is 0, the change with the initial
            derivative is used instead, or 1 if that is 0 too.
        max_steps : int, default 100000
            Maximum number of steps, at least 1. More are an error.

        Returns
        -------
        Solution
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
        The growth rate is proportional to the concentration ``y[0]``, which decreases as
        particles grow. The integration stops when it is 0.5:

        >>> import numpy as np
        >>> import pbelib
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
        >>> print(f"{solution.t[-1]:.2f}")
        2.77
        """
        shape = (self._grid.ncells,)
        arguments = solve_arguments(
            shape,
            tspan,
            vector("u0", u0),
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
            data = solution_data(shape, 3, core.solve(arguments))
        return Solution(
            grid=self._grid,
            t=data.t,
            u=data.u,
            y=data.y,
            losses=Losses(*data.losses.T),
            stop_reason=data.stop_reason,
            statistics=data.statistics,
        )

    def __repr__(self) -> str:
        return f"<Pbe1: ncells={self._grid.ncells}>"
