"""Tests of `solve` with two internal coordinates, and of the solvers of SciPy."""

from typing import Any, Literal

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pbelib import (
    Aggregation2,
    Breakage2,
    Daughters,
    Daughters2,
    Flow2,
    Grid1,
    Grid2,
    Growth2,
    IntegrationError,
    Pbe2,
    Source2,
    kernels,
)
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import spsolve
from scipy.special import i0

METHODS: tuple[Literal["bdf", "tsit45"], ...] = ("bdf", "tsit45")


def exponential(grid: Grid2) -> np.ndarray:
    """Cell averages of an exponential distribution."""
    return grid.cell_averages(lambda x1, x2: np.exp(-x1 - x2))


def difference(grid: Grid2, u: np.ndarray, expected: np.ndarray) -> float:
    """Sum of the differences of all cells, relative to the number of particles."""
    return grid.moment(np.abs(u - expected), (0, 0)) / grid.moment(expected, (0, 0))


@pytest.mark.parametrize("method", METHODS)
def test_aggregation(method):
    """Eq. B10 of Vale and McKenna (2005), for a constant frequency."""
    axis = Grid1.geometric(0, 40, 1.15, 24)
    grid = Grid2(axis, axis)
    u0 = exponential(grid)
    pbe = Pbe2(grid, aggregation=Aggregation2(kernels.total(kernels.constant(1))))
    solution = pbe.solve((0, 2), u0, t_eval=[0, 1, 2], method=method)
    assert_array_equal(solution.t, [0, 1, 2])
    assert solution.u.shape == (3, 24, 24)
    assert solution.y.shape == (3, 0)
    assert solution.losses.moments.shape == (3, 2)
    assert solution.stop_reason == "completed"
    assert_array_equal(solution.u[0], u0)
    exact = grid.cell_averages(
        lambda x1, x2: 0.25 * np.exp(-x1 - x2) * i0(2 * np.sqrt(0.5 * x1 * x2))
    )
    assert difference(grid, solution.u[-1], exact) < 0.06
    n0 = grid.moment(u0, (0, 0))
    expected = 2 * n0 / (2 + n0 * solution.t)
    assert_allclose(solution.moment((0, 0)), expected, rtol=1e-5)
    for axis, orders in enumerate([(1, 0), (0, 1)]):
        mass = solution.moment(orders) + solution.losses.moments[:, axis]
        # The implicit method is conservative only within the tolerance
        tolerance = 1e-7 if method == "bdf" else 1e-12
        assert_allclose(mass, grid.moment(u0, orders), rtol=tolerance)


@pytest.mark.parametrize("method", METHODS)
def test_growth(method):
    """Constant growth moves the distribution."""
    grid = Grid2(Grid1.linear(0, 10, 60), Grid1.linear(0, 8, 48))

    def peak(x1, x2):
        return np.exp(-((x1 - 3) ** 2) - (x2 - 4) ** 2)

    pbe = Pbe2(grid, growth=Growth2(1.5, -0.5))
    solution = pbe.solve((0, 2), grid.cell_averages(peak), t_eval=[2], method=method)
    exact = grid.cell_averages(lambda x1, x2: peak(x1 - 3, x2 + 1))
    assert difference(grid, solution.u[0], exact) < 0.0025


def test_scipy():
    """The solvers of SciPy give the exact solution with `rhs` and both Jacobians.

    The fragments have the composition of the particles, so the number of particles is
    that for one coordinate, and the components can be exchanged.
    """
    axis = Grid1.logarithmic(1e-3, 20, 20)
    grid = Grid2(axis, axis)
    u0 = exponential(grid)
    uniform = Daughters2.same_composition(Daughters.uniform())
    pbe = Pbe2(grid, breakage=Breakage2(lambda x1, x2, t, y: x1 + x2, uniform))
    expected = pbe.solve((0, 1), u0, rtol=1e-8).u[-1]
    assert_allclose(grid.moment(expected, (0, 0)), 3, rtol=0.03)
    assert_allclose(expected, expected.T, rtol=1e-6)
    for jacobian in (pbe.jacobian, pbe.approximate_jacobian):
        result = solve_ivp(
            pbe.rhs,
            (0, 1),
            u0.ravel(),
            method="BDF",
            jac=jacobian,
            rtol=1e-6,
            atol=1e-8,
        )
        assert result.success
        u = result.y[:, -1].reshape(grid.shape)
        assert difference(grid, u, expected) < 1e-4


def test_same_result_as_scipy():
    """Both modes give the same solution for all terms, coupled with the environment."""
    grid = Grid2(Grid1.geometric(0, 12, 1.2, 12), Grid1.geometric(0, 10, 1.2, 10))
    u0 = exponential(grid)
    halves = Daughters2.same_composition(Daughters.equal(2))
    pbe = Pbe2(
        grid,
        aggregation=Aggregation2(kernels.total(kernels.sum(0.1))),
        breakage=Breakage2(lambda x1, x2, t, y: 0.1 * t * x1, halves),
        growth=Growth2(
            lambda x1, x2, t, y: y[1], 0.1, nucleation=lambda t, y: 3 * y[1], order=1
        ),
        source=Source2(lambda x1, x2, t, y: 0.1 * np.exp(-x1 - x2)),
        flow=Flow2(lambda t, y: y[0], inflow=0.5, outflow=0.2),
    )

    def dydt(t, u, y):
        assert u.shape == grid.shape
        return [0.3, -0.2 * y[1] * grid.moment(u, (1, 1)) + 0.1 * t]

    def rhs(t, state):
        u, y = state[:-2], state[-2:]
        return np.concatenate([pbe.rhs(t, u, y), dydt(t, u.reshape(grid.shape), y)])

    y0 = [2, 0.5]
    expected = solve_ivp(
        rhs, (0, 2), [*u0.ravel(), *y0], rtol=1e-9, atol=1e-11, t_eval=[1, 2]
    ).y.T
    for method in METHODS:
        solution = pbe.solve(
            (0, 2), u0, y0=y0, dydt=dydt, t_eval=[1, 2], method=method, rtol=1e-8
        )
        u = solution.u.reshape(2, -1)
        assert_allclose(u, expected[:, :-2], atol=1e-5 * u0.max(), rtol=0)
        assert_allclose(solution.y, expected[:, -2:], rtol=1e-5)


def test_steady_state():
    """The sparse Jacobian can be used to find the steady state of a crystallizer."""
    grid = Grid2(Grid1.linear(0, 12, 30), Grid1.linear(0, 10, 25))
    pbe = Pbe2(
        grid,
        growth=Growth2(1.0, 0.5, order=1),
        source=Source2(lambda x1, x2, t, y: np.exp(-x1 - x2)),
        flow=Flow2(1.0, inflow=1.0, outflow=1.0),
    )
    # The equation is linear
    zero = np.zeros(grid.shape)
    steady = spsolve(pbe.jacobian(0, zero), -pbe.rhs(0, zero).ravel())
    assert np.abs(pbe.rhs(0, steady)).max() < 1e-12
    solution = pbe.solve((0, 40), zero, t_eval=[40])
    assert_allclose(solution.u[0].ravel(), steady, atol=1e-5)
    assert_allclose(solution.moment((0, 0)), 1, rtol=1e-2)


@pytest.mark.parametrize("method", METHODS)
def test_stop(method):
    """The integration stops when the condition is met. A vector is also accepted."""
    grid = Grid2(Grid1([0, 1]), Grid1([0, 1, 2]))
    pbe = Pbe2(grid, source=Source2(lambda x1, x2, t, y: 2 * t))
    solution = pbe.solve(
        (0, 10),
        [0, 0],
        y0=9,
        t_eval=[1, 2, 5],
        stop=lambda t, u, y: u[0, 1] - y[0],
        method=method,
        atol_u=1e-9,
    )
    assert solution.stop_reason == "condition"
    assert_allclose(solution.t, [1, 2, 3], rtol=1e-5)
    assert_allclose(solution.u[-1], [[9, 9]], rtol=1e-8)
    assert_array_equal(solution.y, [[9], [9], [9]])
    assert solution.statistics.steps > 0
    empty = pbe.solve((0, 1), [0, 0], t_eval=[], method=method, atol_u=1e-9)
    assert empty.u.shape == (0, 1, 2)
    assert empty.losses.upper.shape == (0, 2)


def test_threads_option():
    """The number of threads does not change the results, and exceptions still work."""
    axis = Grid1.geometric(0, 20, 1.3, 12)
    grid = Grid2(axis, axis)
    u0 = exponential(grid)

    def frequency(x1, x2, xp1, xp2, t, y):
        return y[0] * (x1 + xp1) + x2 + xp2

    solutions = [
        Pbe2(grid, aggregation=Aggregation2(frequency), threads=threads).solve(
            (0, 1), u0, y0=[1.0], dydt=lambda t, u, y: -y
        )
        for threads in (1, 4)
    ]
    assert_array_equal(solutions[0].u, solutions[1].u)
    error = RuntimeError("mine")

    def fail(*arguments):
        raise error

    with pytest.raises(RuntimeError) as info:
        Pbe2(grid, aggregation=Aggregation2(fail), threads=4).solve((0, 1), u0)
    assert info.value is error
    for threads in (0, -1):
        with pytest.raises(ValueError, match="threads"):
            Pbe2(grid, threads=threads)


@pytest.mark.parametrize("name", ["dydt", "stop", "rate"])
def test_exceptions(name: str):
    """The exceptions of functions are not changed, also during the integration."""
    error = RuntimeError("mine")

    def function(t, *arguments):
        if t > 0.5:
            raise error
        return 1.0

    rate: Any = (lambda x1, x2, t, y: function(t)) if name == "rate" else 1
    pbe = Pbe2(Grid2(Grid1([0, 1]), Grid1([0, 1])), source=Source2(rate))
    options: dict[str, Any] = {} if name == "rate" else {name: function}
    for method in METHODS:
        with pytest.raises(RuntimeError) as info:
            pbe.solve((0, 1), [[0]], y0=[0], method=method, **options)
        assert info.value is error


def test_errors():
    """Failures of the solver and invalid arguments have different exceptions."""
    grid = Grid2(Grid1([0, 1]), Grid1([0, 1, 2]))
    pbe = Pbe2(grid, source=Source2(lambda x1, x2, t, y: np.cos(50 * t)))
    with pytest.raises(IntegrationError, match="maximum number of steps"):
        pbe.solve((0, 10), [[0, 0]], max_steps=10)
    with pytest.raises(ValueError, match="`u0` must have the shape of the grid"):
        pbe.solve((0, 1), [[0], [0]])
    with pytest.raises(ValueError, match="2 values, not a number"):
        pbe.solve((0, 1), [0, 0], y0=[1, 1], dydt=lambda t, u, y: 1.0)
    with pytest.raises(TypeError, match="not a Boolean"):
        pbe.solve((0, 1), [0, 0], stop=lambda t, u, y: t > 0.5)


def test_equation_in_its_own_functions():
    """A function of `solve` can use the same equation, for example for a balance."""
    grid = Grid2(Grid1.linear(0, 10, 20), Grid1.linear(0, 10, 20))
    u0 = grid.cell_averages(lambda x1, x2: x1 * x2 * np.exp(-2 * x1 - 2 * x2))
    growth = Growth2(lambda x1, x2, t, y: y[0], lambda x1, x2, t, y: y[0])
    pbe = Pbe2(grid, growth=growth)

    def solute(t, u, y):
        return [-grid.moment(pbe.rhs(t, u, y), (1, 0))]

    solution = pbe.solve((0, 2), u0, y0=[1.0], dydt=solute)
    assert solution.y[-1, 0] < 0.95
    total = solution.y[:, 0] + solution.moment((1, 0))
    assert_allclose(total, 1 + grid.moment(u0, (1, 0)))
