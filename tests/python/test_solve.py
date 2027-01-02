"""Tests of both modes: `solve`, and the solvers of SciPy."""

import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pbelib import (
    Aggregation,
    Breakage,
    Daughters,
    Flow,
    Grid1,
    Growth,
    IntegrationError,
    Pbe1,
    Source,
    kernels,
)
from scipy.integrate import solve_ivp
from scipy.optimize import root

METHODS: tuple[Literal["bdf", "tsit45"], ...] = ("bdf", "tsit45")


@pytest.mark.parametrize("method", METHODS)
def test_aggregation(method):
    """The number of particles is the analytical one, and the mass is conserved."""
    grid = Grid1.geometric(0, 100, 1.1, 60)
    u0 = grid.cell_averages(lambda x: np.exp(-x))
    pbe = Pbe1(grid, aggregation=Aggregation(kernels.constant(1)))
    times = [0, 1, 5, 20]
    solution = pbe.solve((0, 20), u0, t_eval=times, method=method)
    assert_array_equal(solution.t, times)
    assert solution.u.shape == (4, 60)
    assert solution.y.shape == (4, 0)
    assert solution.stop_reason == "completed"
    n0 = grid.moment(u0, 0)
    assert_allclose(solution.moment(0), 2 * n0 / (2 + n0 * solution.t), rtol=1e-4)
    mass = solution.moment(1) + solution.losses.moment
    assert_allclose(mass, grid.moment(u0, 1), rtol=1e-12)
    assert solution.losses.moment[-1] > 0


def test_same_result_as_scipy():
    """Both modes give the same solution for all terms, coupled with the environment."""
    grid = Grid1.geometric(0, 20, 1.05, 50)
    u0 = grid.cell_averages(lambda x: np.exp(-x))
    pbe = Pbe1(
        grid,
        aggregation=Aggregation(kernels.sum(0.1)),
        breakage=Breakage(lambda x, t, y: 0.1 * t * x, Daughters.uniform()),
        growth=Growth(lambda x, t, y: y[1], nucleation=lambda t, y: 3 * y[1]),
        source=Source(lambda x, t, y: 0.1 * np.exp(-x)),
        flow=Flow(lambda t, y: y[0], inflow=0.5, outflow=0.2),
    )

    def dydt(t, u, y):
        return [0.3, -0.2 * y[1] * grid.moment(u, 2) + 0.1 * t]

    def rhs(t, state):
        u, y = state[:50], state[50:]
        return np.concatenate([pbe.rhs(t, u, y), dydt(t, u, y)])

    y0 = [2, 0.5]
    expected = solve_ivp(
        rhs, (0, 2), [*u0, *y0], method="LSODA", rtol=1e-9, atol=1e-11, t_eval=[1, 2]
    ).y.T
    for method in METHODS:
        solution = pbe.solve(
            (0, 2), u0, y0=y0, dydt=dydt, t_eval=[1, 2], method=method, rtol=1e-8
        )
        assert_allclose(solution.u, expected[:, :50], atol=1e-5 * u0[0], rtol=0)
        assert_allclose(solution.y, expected[:, 50:], rtol=1e-5)


def test_scipy_with_jacobian():
    """The Jacobian can be used by the implicit methods of SciPy."""
    grid = Grid1.linear(0, 10, 50)
    u0 = grid.cell_averages(lambda x: np.exp(-x))
    pbe = Pbe1(grid, breakage=Breakage(lambda x, t, y: x, Daughters.uniform()))
    result = solve_ivp(
        pbe.rhs, (0, 2), u0, method="BDF", jac=pbe.jacobian, rtol=1e-7, atol=1e-10
    )
    assert result.success
    solution = pbe.solve((0, 2), u0, rtol=1e-7)
    assert_allclose(result.y[:, -1], solution.u[-1], atol=1e-5 * u0[0], rtol=0)


def test_steady_state():
    """The steady state of a crystallizer is an exponential, by `root` and by `solve`."""
    grid = Grid1.linear(0, 15, 150)
    pbe = Pbe1(
        grid,
        growth=Growth(1.0, nucleation=1.0),
        flow=Flow(1.0, inflow=1.0, outflow=1.0),
    )
    exact = grid.cell_averages(lambda x: np.exp(-x))
    result = root(
        lambda u: pbe.rhs(0, u),
        np.zeros(150),
        jac=lambda u: pbe.jacobian(0, u),
        tol=1e-10,
    )
    assert result.success
    assert np.abs(pbe.rhs(0, result.x)).max() < 1e-8
    assert_allclose(result.x, exact, atol=1e-3)
    solution = pbe.solve((0, 40), np.zeros(150), t_eval=[40])
    assert_allclose(solution.u[0], result.x, atol=1e-4)


@pytest.mark.parametrize("method", METHODS)
def test_stop(method):
    """The integration stops when the condition is met."""
    pbe = Pbe1(Grid1.linear(0, 1, 1), source=Source(lambda x, t, y: 2 * t))
    solution = pbe.solve(
        (0, 10),
        [0],
        y0=9,
        t_eval=[1, 2, 5],
        stop=lambda t, u, y: u[0] - y[0],
        method=method,
        atol_u=1e-9,
    )
    assert solution.stop_reason == "condition"
    assert_allclose(solution.t, [1, 2, 3], rtol=1e-5)
    assert_allclose(solution.u[-1], 9, rtol=1e-8)
    assert_array_equal(solution.y, [[9], [9], [9]])


@pytest.mark.parametrize("method", METHODS)
def test_stop_without_sign(method):
    """A condition that stays 0 does not stop the solver, and a Boolean is an error."""
    pbe = Pbe1(Grid1.linear(0, 1, 1), source=Source(1))
    solution = pbe.solve((0, 10), [1], stop=lambda t, u, y: 0.0, method=method)
    assert (solution.stop_reason, solution.t[-1]) == ("completed", 10)
    conditions: tuple[Any, ...] = (
        lambda t, u, y: t > 5,
        lambda t, u, y: u[0] > 5,
        lambda t, u, y: np.array(t > 5),
    )
    for condition in conditions:
        with pytest.raises(TypeError, match="not a Boolean"):
            pbe.solve((0, 10), [1], stop=condition, method=method)


def test_steps():
    """Without `t_eval`, all steps are stored."""
    pbe = Pbe1(Grid1.linear(0, 1, 2), source=Source(1))
    solution = pbe.solve((1, 3), [0, 1])
    assert len(solution.t) == solution.statistics.steps + 1
    assert (solution.t[0], solution.t[-1]) == (1, 3)
    assert solution.statistics.rhs_evaluations > 0
    assert solution.statistics.jacobian_evaluations > 0
    assert_allclose(solution.u[-1], [2, 3], rtol=1e-6)
    assert pbe.solve((1, 3), [0, 1], method="tsit45").statistics.jacobian_evaluations == 0


def test_tolerances():
    """The tolerances reach the solver."""
    grid = Grid1.linear(0, 10, 20)
    u0 = grid.cell_averages(lambda x: np.exp(-x))
    pbe = Pbe1(grid, breakage=Breakage(lambda x, t, y: x * y[0], Daughters.uniform()))

    def steps(**options) -> int:
        solution = pbe.solve(
            (0, 5), u0, y0=[1.0], dydt=lambda t, u, y: -y * (1 + np.cos(9 * t)), **options
        )
        return solution.statistics.steps

    default = steps()
    assert steps(rtol=1e-9) > 1.5 * default
    assert steps(atol_u=1e3, atol_y=1e3) < 0.5 * default
    assert steps(atol_y=[1e-6]) > 0
    with pytest.raises(ValueError, match="atol_y"):
        steps(atol_y=[1, 1])


@pytest.mark.parametrize("name", ["dydt", "stop"])
def test_exceptions(name: str):
    """The exceptions of functions are not changed, also during the integration."""
    pbe = Pbe1(Grid1.linear(0, 1, 2), source=Source(1))
    error = RuntimeError("mine")

    def function(t, u, y):
        if t > 0.5:
            raise error
        return 1.0

    options: dict[str, Any] = {name: function}
    with pytest.raises(RuntimeError) as info:
        pbe.solve((0, 1), [0, 0], y0=[0], **options)
    assert info.value is error


def test_errors():
    """Failures of the solver and invalid arguments have different exceptions."""
    pbe = Pbe1(Grid1.linear(0, 1, 2), source=Source(lambda x, t, y: np.cos(50 * t)))
    with pytest.raises(IntegrationError, match="maximum number of steps"):
        pbe.solve((0, 10), [0, 0], max_steps=10)
    with pytest.raises(ValueError, match="'bdf' or 'tsit45'"):
        pbe.solve((0, 1), [0, 0], method="rk4")  # type: ignore
    with pytest.raises(ValueError, match="u0"):
        pbe.solve((0, 1), [0, 0, 0])
    with pytest.raises(ValueError, match="2 values, not a number"):
        pbe.solve((0, 1), [0, 0], y0=[1, 1], dydt=lambda t, u, y: 1.0)
    with pytest.raises(ValueError, match=r"derivatives of y must return .* \(2,\)"):
        pbe.solve((0, 1), [0, 0], y0=[1, 1], dydt=lambda t, u, y: [1.0])
    for steps in (0, -1):
        with pytest.raises(ValueError, match="max_steps"):
            pbe.solve((0, 1), [0, 0], max_steps=steps)
    for times in ([0, 2], [0, np.nan]):
        with pytest.raises(ValueError, match="`t_eval`"):
            pbe.solve((0, 1), [0, 0], t_eval=times)
    with pytest.raises(ValueError, match="rtol"):
        pbe.solve((0, 1), [0, 0], rtol=-1)


def test_names_in_errors():
    """Arguments with a wrong type are named in the error."""
    pbe = Pbe1(Grid1.linear(0, 1, 2), source=Source(1))
    invalid: Any = "a"
    for name in ("rtol", "atol_u", "max_steps"):
        options: dict[str, Any] = {name: invalid}
        with pytest.raises(TypeError, match=name):
            pbe.solve((0, 1), [0, 0], **options)


def test_no_times():
    """Without times, the solution is empty."""
    pbe = Pbe1(Grid1.linear(0, 1, 2), source=Source(1))
    solution = pbe.solve((0, 1), [0, 0], t_eval=[])
    assert solution.u.shape == (0, 2)
    assert solution.losses.moment.shape == (0,)


@pytest.mark.parametrize("method", METHODS)
def test_depletion(method):
    """A rate can become slightly negative when the solute is used up."""
    grid = Grid1.linear(0, 10, 50)
    u0 = grid.cell_averages(lambda x: np.exp(-x))
    growth = Growth(lambda x, t, y: y[0], nucleation=lambda t, y: y[0])
    lowest = []

    def dydt(t, u, y):
        lowest.append(y[0])
        return -y * (1 + 50 * grid.moment(u, 2))

    pbe = Pbe1(grid, growth=growth)
    solution = pbe.solve((0, 50), u0, y0=[1.0], dydt=dydt, method=method)
    assert min(lowest) < 0
    assert_allclose(solution.y[-1], 0, atol=1e-6)
    # No particles are removed, except by dissolution at a slightly negative growth rate.
    # The errors of the integration are below the tolerance of 1e-6
    balance = solution.moment(0) + solution.losses.lower
    assert np.all(np.diff(balance) >= -1e-9)
    assert solution.losses.lower[-1] < 1e-6


def test_equation_in_its_own_functions():
    """A function of `solve` can use the same equation, for example for a balance."""
    grid = Grid1.linear(0, 10, 50)
    u0 = grid.cell_averages(lambda x: x * np.exp(-2 * x))
    pbe = Pbe1(grid, growth=Growth(lambda x, t, y: y[0]))

    def solute(t, u, y):
        return [-grid.moment(pbe.rhs(t, u, y), 1)]

    solution = pbe.solve((0, 2), u0, y0=[1.0], dydt=solute)
    assert solution.y[-1, 0] < 0.8
    assert_allclose(solution.y[:, 0] + solution.moment(1), 1 + grid.moment(u0, 1))


def test_threads():
    """Several threads can use the same equation."""
    grid = Grid1.geometric(0, 100, 1.1, 60)
    u0 = grid.cell_averages(lambda x: np.exp(-x))
    pbe = Pbe1(grid, aggregation=Aggregation(kernels.constant(1)))
    with ThreadPoolExecutor(4) as pool:
        solutions = list(pool.map(lambda _: pbe.solve((0, 10), u0), range(8)))
    for solution in solutions:
        assert_array_equal(solution.u, solutions[0].u)


def slow_problem() -> Pbe1:
    """Create a problem with enough steps to be interrupted."""
    return Pbe1(Grid1.linear(0, 1, 100), growth=Growth(1.0), source=Source(1.0))


def test_interrupt():
    """Ctrl-C stops the integration, also if no function of the user is called.

    The signal comes from another thread, which can only run if `solve` allows it.
    """
    timer = threading.Timer(0.3, signal.raise_signal, [signal.SIGINT])
    # Processes that a shell starts in the background ignore the signal
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        timer.start()
        start = time.perf_counter()
        with pytest.raises(KeyboardInterrupt):
            slow_problem().solve(
                (0, 1e7), np.zeros(100), t_eval=[1e7], method="tsit45", max_steps=10**9
            )
        assert time.perf_counter() - start < 10
    finally:
        signal.signal(signal.SIGINT, previous)
