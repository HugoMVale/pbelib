"""Tests of the terms and of the right-hand side."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pbelib
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pbelib import (
    Aggregation,
    Breakage,
    Daughters,
    Flow,
    Grid1,
    Growth,
    Invariant,
    Pbe1,
    Source,
    kernels,
)

# The same data as in the tests of the Rust library
REFERENCE = json.loads(
    (Path(__file__).parents[2] / "crates/pbelib/tests/data/pbepack.json").read_text()
)
KERNELS = [
    kernels.constant(2),
    kernels.sum(2),
    kernels.product(2),
    kernels.brownian(2),
    kernels.shear(2),
]


def exponential(grid: Grid1) -> np.ndarray:
    """Cell averages of an exponential distribution."""
    return grid.cell_averages(lambda x: np.exp(-x))


@pytest.mark.parametrize("case", REFERENCE["aggregation"])
def test_aggregation_reference(case: dict):
    """Aggregation agrees with pbepack, except in the last cell (error of pbepack)."""
    grid = Grid1(REFERENCE["grids"][case["grid"]]["edges"])
    kernel = {"constant": kernels.constant, "sum": kernels.sum}[case["kernel"]](1)
    pbe = Pbe1(grid, aggregation=Aggregation(kernel, moment=case["moment"]))
    expected = np.subtract(case["birth"], case["death"])[:-1]
    scale = max(np.max(case["birth"]), np.max(case["death"]))
    assert_allclose(pbe.rhs(0, case["u"])[:-1], expected, atol=1e-12 * scale, rtol=0)


@pytest.mark.parametrize("case", REFERENCE["breakage"])
def test_breakage_reference(case: dict):
    """Breakage agrees with pbepack, if there are no particles in the first cell."""
    grid = Grid1(REFERENCE["grids"][case["grid"]]["edges"])
    term = Breakage(lambda x, t, y: x, Daughters.uniform(), moment=case["moment"])
    u = np.array(case["u"])
    u[0] = 0
    death = np.array(case["death"])
    death[0] = 0
    expected = np.array(case["birth"]) - death
    # The integrals of pbepack are not exact for moment 3
    atol = (1e-12 if case["moment"] == 1 else 2e-3) * max(
        np.max(case["birth"]), death.max()
    )
    assert_allclose(Pbe1(grid, breakage=term).rhs(0, u), expected, atol=atol, rtol=0)


@pytest.mark.parametrize("kernel", KERNELS, ids=lambda kernel: kernel.name)
def test_kernels(kernel: kernels.Kernel):
    """The built-in kernels are the same as their functions in Python."""
    grid = Grid1.logarithmic(1e-3, 10, 20)
    u = exponential(grid)
    functions = [kernel, Invariant(kernel), lambda x1, x2, t, y: kernel(x1, x2)]
    native, *others = [
        Pbe1(grid, aggregation=Aggregation(f)).rhs(0, u) for f in functions
    ]
    assert np.abs(native).max() > 0
    for other in others:
        assert_allclose(other, native, rtol=1e-11)
    assert kernel(1, 1) == 2 * {"sum": 2, "brownian": 4, "shear": 8}.get(kernel.name, 1)


def test_numbers_and_functions():
    """A number, an invariant function and a function give the same result."""
    grid = Grid1.linear(0, 5, 10)
    u = exponential(grid)
    results = [
        Pbe1(
            grid,
            aggregation=Aggregation(value),
            breakage=Breakage(value, Daughters.uniform()),
            growth=Growth(value, nucleation=scalar),
            source=Source(value),
            flow=Flow(scalar, scalar, scalar, inlet=value, volume_change=scalar),
        ).rhs(0, u)
        for value, scalar in (
            (2, 2),
            (Invariant(lambda *x: 2 * np.ones_like(x[0])), 2.0),
            (lambda *arguments: 2, lambda t, y: 2),
        )
    ]
    assert_allclose(results[1], results[0], rtol=1e-14)
    assert_allclose(results[2], results[0], rtol=1e-14)


def test_daughters():
    """The definitions of the fragments are equivalent, for any conserved moment."""
    grid = Grid1.logarithmic(1e-2, 10, 20)
    u = exponential(grid)

    def rhs(daughters, moment: float = 1) -> np.ndarray:
        return Pbe1(grid, breakage=Breakage(1.0, daughters, moment)).rhs(0, u)

    uniform = rhs(Daughters.uniform())
    for other in (
        Daughters.self_similar(lambda z: np.full(z.shape, 2)),
        Invariant(lambda x, xp: 2 / xp),
        lambda x, xp, t, y: 2 / xp,
    ):
        assert_allclose(rhs(other), uniform, rtol=1e-12)
    diameter = Invariant(lambda x, xp: 6 * x**2 / xp**3)
    # The distribution is averaged differently, but is the same
    assert_allclose(rhs(diameter, 3), rhs(Daughters.uniform(), 3), rtol=1e-9)
    halves = rhs(Daughters.equal(2))
    assert_allclose(rhs(Daughters.discrete([(0.5, 2)])), halves)
    assert np.abs(halves - uniform).max() > 0.1
    assert repr(Daughters.equal(2)) == "Daughters.equal(2)"


def test_arguments_of_functions():
    """Functions receive arrays, the time and the environment, only when needed."""
    grid = Grid1.linear(0, 1, 4)
    calls = []

    def rate(x, t, y):
        calls.append((x, t, y))
        return y[0] * t * np.ones(len(x))

    pbe = Pbe1(grid, breakage=Breakage(rate, Daughters.uniform()))
    first = pbe.rhs(2, np.ones(4), 3)
    assert_allclose(pbe.rhs(2, 2 * np.ones(4), [3.0]), 2 * first)
    assert len(calls) == 1
    x, t, y = calls[0]
    assert_array_equal(x, grid.centers)
    assert t == 2
    assert_array_equal(y, [3])
    assert_allclose(pbe.rhs(4, np.ones(4), 3), 2 * first)
    assert len(calls) == 2

    calls.clear()
    pbe = Pbe1(grid, source=Source(Invariant(lambda x: rate(x, 1, [1]))))
    for t in range(3):
        assert_allclose(pbe.rhs(t, np.ones(4)), 1)
    assert len(calls) == 1


def test_growth_options():
    """The options of growth reach the native module."""
    grid = Grid1.linear(0, 1, 10)
    u = exponential(grid)
    order5 = Pbe1(grid, growth=Growth(1.0)).rhs(0, u)
    order1 = Pbe1(grid, growth=Growth(1.0, order=1)).rhs(0, u)
    assert_allclose(order1[1:], -np.diff(u) / 0.1)
    assert np.abs(order5 - order1).max() > 1e-3
    closed = Pbe1(grid, growth=Growth(1.0, order=1, out_of_domain="move"))
    assert_allclose(closed.rhs(0, u)[-1], u[-2] / 0.1)
    assert closed.losses(0, u).upper == 0
    # Nuclei enter the first cell, and depend on time and environment
    pbe = Pbe1(grid, growth=Growth(0.0, nucleation=lambda t, y: t * y[1]))
    assert_allclose(pbe.rhs(2, u, [0, 3]), 6 / 0.1 * (np.arange(10) == 0))


def test_losses():
    """The losses are what is missing in the balances, unless particles are moved."""
    grid = Grid1.linear(1, 5, 20)
    u = exponential(grid)
    particles = grid.moment(u, 0)

    aggregation = Aggregation(kernels.constant(1))
    pbe = Pbe1(grid, aggregation=aggregation)
    losses = pbe.losses(0, u)
    assert isinstance(losses, pbelib.Losses)
    assert losses.moment > 1e-3 * particles
    assert_allclose(grid.moment(pbe.rhs(0, u), 1), -losses.moment)
    pbe = Pbe1(grid, breakage=Breakage(1.0, Daughters.uniform()))
    assert_allclose(grid.moment(pbe.rhs(0, u), 1), -pbe.losses(0, u).moment)
    for rate in (1.0, -1.0):
        pbe = Pbe1(grid, growth=Growth(rate))
        losses = pbe.losses(0, u)
        assert (losses.upper > 0, losses.lower > 0) == (rate > 0, rate < 0)
        assert_allclose(grid.moment(pbe.rhs(0, u), 0), -losses.upper - losses.lower)

    pbe = Pbe1(
        grid,
        aggregation=Aggregation(kernels.constant(1), out_of_domain="move"),
        breakage=Breakage(1.0, Daughters.uniform(), out_of_domain="move"),
    )
    assert pbe.losses(0, u) == (0, 0, 0)
    assert abs(grid.moment(pbe.rhs(0, u), 1)) < 1e-13


def test_flow():
    """The rates are those of the equation of a mixed tank."""
    grid = Grid1.linear(0, 1, 5)
    u = exponential(grid)
    flow = Flow(lambda t, y: y[0], inflow=3, outflow=1, inlet=lambda x, t, y: t)
    assert_allclose(Pbe1(grid, flow=flow).rhs(7, u, [2]), (3 * 7 - (1 + 2) * u) / 2)
    flow = Flow(2, inflow=3, outflow=lambda t, y: 1, volume_change=lambda t, y: 0)
    assert_allclose(Pbe1(grid, flow=flow).rhs(0, u), -u / 2)


def test_several_terms():
    """The rates of all terms are added."""
    grid = Grid1.linear(0, 5, 10)
    u = exponential(grid)
    terms: dict[str, Any] = {
        "aggregation": Aggregation(kernels.constant(1)),
        "breakage": Breakage(1.0, Daughters.equal(2)),
        "growth": Growth(1.0),
        "source": Source(1.0),
    }
    total = np.zeros(10)
    for name, term in terms.items():
        one = Pbe1(grid, **{name: term}).rhs(0, u)
        twice: dict[str, Any] = {name: [term, term]}
        assert_allclose(Pbe1(grid, **twice).rhs(0, u), 2 * one)
        total += one
    assert_allclose(Pbe1(grid, **terms).rhs(0, u), total, atol=1e-14)
    assert_array_equal(Pbe1(grid).rhs(0, u), 0)


def test_jacobian():
    """The element [i, j] is the derivative of `rhs[i]` with respect to `u[j]`."""
    grid = Grid1.linear(0, 5, 10)
    u = exponential(grid)
    pbe = Pbe1(grid, aggregation=Aggregation(kernels.sum(1)), growth=Growth(1.0))
    jacobian = pbe.jacobian(0, u)
    assert jacobian.shape == (10, 10)
    for j in range(10):
        step = 1e-6 * (np.arange(10) == j)
        difference = (pbe.rhs(0, u + step) - pbe.rhs(0, u - step)) / 2e-6
        assert_allclose(jacobian[:, j], difference, atol=1e-6)


def failing(*arguments):
    """Raise an exception, like a wrong function of a user."""
    raise ZeroDivisionError("mine")


@pytest.mark.parametrize(
    "terms",
    [
        {"aggregation": Aggregation(failing)},
        {"breakage": Breakage(failing, Daughters.uniform())},
        {"breakage": Breakage(1, failing)},
        {"growth": Growth(failing)},
        {"growth": Growth(1, nucleation=failing)},
        {"source": Source(failing)},
        {"flow": Flow(failing)},
        {"flow": Flow(1, inlet=failing)},
    ],
)
def test_exceptions_of_functions(terms: dict):
    """The exceptions of functions reach the caller, and later calls are not affected."""
    pbe = Pbe1(Grid1.linear(0, 1, 3), **terms)
    for _ in range(2):
        with pytest.raises(ZeroDivisionError, match="mine"):
            pbe.rhs(0, np.ones(3))
    with pytest.raises(ZeroDivisionError, match="mine"):
        pbe.solve((0, 1), np.ones(3))


def test_exceptions_of_invariant_functions():
    """Invariant functions can fail when the equation is built."""
    grid = Grid1.linear(0, 1, 3)
    with pytest.raises(ZeroDivisionError, match="mine"):
        Pbe1(grid, breakage=Breakage(1, Daughters.self_similar(failing)))
    with pytest.raises(ValueError, match="volume"):
        Pbe1(grid, breakage=Breakage(1, Invariant(lambda x, xp: 1 / xp)))
    with pytest.raises(ValueError, match="negative"):
        # The volume is right
        Pbe1(
            grid,
            breakage=Breakage(1, Daughters.self_similar(lambda z: 2 + 40 * (z - 2 / 3))),
        )


def test_wrong_results():
    """Wrong shapes and values are errors that name the function."""
    grid = Grid1.linear(0, 1, 3)
    u = np.ones(3)
    with pytest.raises(ValueError, match=r"growth rate must return .* \(4,\).* \(3,\)"):
        Pbe1(grid, growth=Growth(lambda x, t, y: x[1:])).rhs(0, u)
    with pytest.raises(TypeError, match="growth rate returned None"):
        Pbe1(grid, growth=Growth(lambda x, t, y: None)).rhs(0, u)  # type: ignore
    with pytest.raises(ValueError, match="aggregation frequency.*negative"):
        Pbe1(grid, aggregation=Aggregation(-1.0)).rhs(0, u)
    with pytest.raises(ValueError, match="source"):
        Pbe1(grid, source=Source(lambda x, t, y: np.nan)).rhs(0, u)
    with pytest.raises(ValueError, match="volume"):
        Pbe1(grid, flow=Flow(0)).rhs(0, u)


def test_invalid_arguments():
    """Invalid terms and states are errors."""
    grid = Grid1.linear(0, 1, 3)
    with pytest.raises(TypeError, match="breakage frequency must be a function or"):
        Pbe1(grid, breakage=Breakage("x", Daughters.uniform()))  # type: ignore
    with pytest.raises(TypeError, match="expected Growth, not Source"):
        Pbe1(grid, growth=Source(1))  # type: ignore
    with pytest.raises(TypeError, match="expected one Flow, not list"):
        Pbe1(grid, flow=[Flow(1), Flow(2)])  # type: ignore
    with pytest.raises(ValueError, match="'discard' or 'move'"):
        Pbe1(grid, growth=Growth(1, out_of_domain="keep"))  # type: ignore
    for order in (2, -1):
        with pytest.raises(ValueError, match="order"):
            Pbe1(grid, growth=Growth(1, order=order))
    with pytest.raises(ValueError, match="at least 2"):
        Daughters.equal(1)
    with pytest.raises(TypeError, match="class methods"):
        Daughters()
    pbe = Pbe1(grid, source=Source(1))
    for u in (np.ones(4), np.ones((3, 1))):
        for method in (pbe.rhs, pbe.jacobian, pbe.losses):
            with pytest.raises(ValueError, match="u"):
                method(0, u)
    assert repr(pbe) == "<Pbe1: ncells=3>"
    assert pbe.grid is grid
