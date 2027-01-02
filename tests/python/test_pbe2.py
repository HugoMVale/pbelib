"""Tests of the terms and of the right-hand side with two internal coordinates."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pbelib import (
    Aggregation,
    Aggregation2,
    Breakage2,
    Daughters,
    Daughters2,
    Flow2,
    Grid1,
    Grid2,
    Growth2,
    Invariant,
    Pbe1,
    Pbe2,
    Source2,
    kernels,
)
from scipy.sparse import csc_array

KERNELS = [
    kernels.constant(2),
    kernels.sum(2),
    kernels.product(2),
    kernels.brownian(2),
    kernels.shear(2),
]
HALVES = Daughters2.same_composition(Daughters.equal(2))


def example(pivots_at_start: tuple[bool, bool] = (False, False)) -> Grid2:
    """Grid with different coordinates, to find exchanged indices."""
    x1, x2 = Grid1.geometric(0, 8, 1.3, 9), Grid1.geometric(0, 5, 1.2, 7)
    return Grid2(x1, x2, pivots_at_start)


def exponential(grid: Grid2) -> np.ndarray:
    """Cell averages of an exponential distribution."""
    return grid.cell_averages(lambda x1, x2: np.exp(-x1 - 2 * x2))


def all_terms(grid: Grid2, scalar: Any = lambda t, y: 0.1 * y[0]) -> Pbe2:
    """Equation with all terms."""
    return Pbe2(
        grid,
        aggregation=Aggregation2(kernels.total(kernels.sum(0.1))),
        breakage=Breakage2(lambda x1, x2, t, y: t * (x1 + 2 * x2), HALVES),
        growth=Growth2(lambda x1, x2, t, y: y[0] + x2, -0.1, nucleation=scalar),
        source=Source2(lambda x1, x2, t, y: np.exp(-x1)),
        flow=Flow2(2.0, scalar, 0.2, inlet=lambda x1, x2, t, y: x1),
    )


@pytest.mark.parametrize("kernel", KERNELS, ids=lambda kernel: kernel.name)
def test_kernels(kernel: kernels.Kernel):
    """The built-in kernels are the same as their functions in Python."""
    grid = example()
    u = exponential(grid)
    probabilities = (0.8, 0.6, 0.1)

    def one(x, xp, t, y):
        return kernel(x, xp)

    def sticking(x1, x2, xp1, xp2):
        f, fp = x1 / (x1 + x2), xp1 / (xp1 + xp2)
        e = 0.8 * f * fp + 0.6 * (f * (1 - fp) + (1 - f) * fp) + 0.1 * (1 - f) * (1 - fp)
        return e * kernel(x1 + x2, xp1 + xp2)

    total = [
        kernels.total(kernel),
        kernels.total(Invariant(kernel)),
        kernels.total(one),
        Invariant(kernels.total(kernel)),
    ]
    with_sticking = [
        *(kernels.sticking(frequency, probabilities) for frequency in total),
        Invariant(sticking),
    ]
    for frequencies in (total, with_sticking):
        native, *others = [
            Pbe2(grid, aggregation=Aggregation2(f)).rhs(0, u) for f in frequencies
        ]
        assert np.abs(native).max() > 0
        for other in others:
            assert_allclose(other, native, rtol=1e-10, atol=1e-14 * np.abs(native).max())


def test_kernels_from_numbers():
    """A number is a constant frequency, and factors for sticking can be repeated."""
    assert kernels.total(2) == kernels.total(kernels.constant(2))
    assert kernels.sticking(2, (1, 0, 0)) == kernels.sticking(kernels.total(2), (1, 0, 0))
    grid = example()
    u = exponential(grid)
    half = (0.5, 0.5, 0.5)
    twice = kernels.sticking(kernels.sticking(4, half), half)
    assert_allclose(
        Pbe2(grid, aggregation=Aggregation2(twice)).rhs(0, u),
        Pbe2(grid, aggregation=Aggregation2(1)).rhs(0, u),
        atol=1e-14,
    )


@pytest.mark.parametrize("moments", [(1, 1), (3, 2)])
def test_conserved_moments(moments):
    """Aggregation and breakage conserve the chosen moments, including the losses."""
    grid = example()
    u = exponential(grid)
    random = Invariant(
        lambda x1, x2, xp1, xp2: (
            (2 * np.prod(moments) * x1 ** (moments[0] - 1) * x2 ** (moments[1] - 1))
            / (xp1 ** moments[0] * xp2 ** moments[1])
        )
    )
    for pbe in (
        Pbe2(grid, aggregation=Aggregation2(1.0, moments)),
        Pbe2(grid, breakage=Breakage2(1.0, HALVES, moments)),
        Pbe2(grid, breakage=Breakage2(1.0, random, moments)),
    ):
        rates, losses = pbe.rhs(0, u), pbe.losses(0, u)
        for axis, orders in enumerate([(moments[0], 0), (0, moments[1])]):
            scale = grid.moment(np.abs(rates), orders)
            balance = grid.moment(rates, orders) + losses.moments[axis]
            assert abs(balance) < 1e-12 * scale
        assert abs(grid.moment(rates, (0, 0))) > 1e-3


def test_numbers_and_functions():
    """A number, an invariant function and a function give the same result."""
    grid = example()
    u = exponential(grid)
    results = [
        Pbe2(
            grid,
            aggregation=Aggregation2(value),
            breakage=Breakage2(value, HALVES),
            growth=Growth2(value, value, nucleation=scalar),
            source=Source2(value),
            flow=Flow2(scalar, scalar, scalar, inlet=value, volume_change=scalar),
        ).rhs(0, u)
        for value, scalar in (
            (2, 2),
            (Invariant(lambda *x: 2 * np.ones_like(x[0])), 2.0),
            (lambda *arguments: 2, lambda t, y: 2),
        )
    ]
    assert_allclose(results[1], results[0], rtol=1e-13)
    assert_allclose(results[2], results[0], rtol=1e-13)


def test_daughters():
    """The definitions of the fragments are equivalent."""
    grid = example()
    u = exponential(grid)

    def rhs(daughters) -> np.ndarray:
        return Pbe2(grid, breakage=Breakage2(1.0, daughters)).rhs(0, u)

    halves = rhs(HALVES)
    assert_allclose(rhs(Daughters2.discrete([(0.5, 0.5, 2)])), halves, atol=1e-15)
    similar = Daughters.self_similar(lambda z: 2)
    uniform = rhs(Daughters2.same_composition(Daughters.uniform()))
    assert_allclose(rhs(Daughters2.same_composition(similar)), uniform, atol=1e-15)
    assert np.abs(halves - uniform).max() > 0.01

    def random(x1, x2, xp1, xp2, *_):
        return 2 / (xp1 * xp2)

    assert_allclose(rhs(random), rhs(Invariant(random)), rtol=1e-12)
    separation = Daughters2.discrete([(1, 0, 1), (0, 1, 1)])
    assert repr(separation) == "Daughters2.discrete([(1.0, 0.0, 1.0), (0.0, 1.0, 1.0)])"
    assert repr(HALVES) == "Daughters2.same_composition(Daughters.equal(2))"


def test_pure_particles():
    """The components separate by breakage, and aggregate only with themselves."""
    grid = example((True, True))
    mixed = np.zeros(grid.shape)
    mixed[3, 2] = 1 / grid.areas[3, 2]
    separation = Daughters2.discrete([(1, 0, 1), (0, 1, 1)])
    rates = Pbe2(grid, breakage=Breakage2(1.0, separation)).rhs(0, mixed) * grid.areas
    expected = np.zeros(grid.shape)
    expected[3, 2], expected[3, 0], expected[0, 2] = -1, 1, 1
    assert_allclose(rates, expected, atol=1e-14)

    pure = grid.pure_averages("x1", lambda x: np.exp(-x))
    pbe = Pbe2(grid, aggregation=Aggregation2(1.0))
    assert np.abs(pbe.rhs(0, pure)[:, 0]).max() > 0
    assert_array_equal(pbe.rhs(0, pure)[:, 1:], 0)


def test_arguments_of_functions():
    """Functions receive arrays, the time and the environment, only when needed."""
    grid = example()
    calls = []

    def rate(x1, x2, t, y):
        calls.append((x1, x2, t, y))
        return y[0] * t * np.ones(x1.shape)

    pbe = Pbe2(grid, breakage=Breakage2(rate, HALVES))
    u = np.ones(grid.shape)
    first = pbe.rhs(2, u, 3)
    assert_allclose(pbe.rhs(2, 2 * u, [3.0]), 2 * first)
    assert len(calls) == 1
    x1, x2, t, y = calls[0]
    assert_allclose(x1, np.repeat(grid.pivots[0], 7))
    assert_allclose(x2, np.tile(grid.pivots[1], 9))
    assert t == 2
    assert_array_equal(y, [3])
    assert_allclose(pbe.rhs(4, u, 3), 2 * first)
    assert len(calls) == 2


def test_growth():
    """The rates belong to the right coordinates, and the options are used."""
    grid = Grid2(Grid1.linear(0, 1, 10), Grid1.linear(0, 2, 8))
    u = exponential(grid)
    for rates, axis, width in (((1, 0), 0, 0.1), ((0, 1), 1, 0.25)):
        pbe = Pbe2(grid, growth=Growth2(*rates, order=1))
        inner = pbe.rhs(0, u).take(range(1, grid.shape[axis]), axis)
        assert_allclose(inner, -np.diff(u, axis=axis) / width, atol=1e-13)
        losses = pbe.losses(0, u)
        last = np.sum((u * grid.areas).take(-1, axis)) / width
        assert_allclose(losses.upper, last * np.array(rates))
        assert_array_equal(losses.lower, 0)
        closed = Pbe2(grid, growth=Growth2(*rates, order=1, out_of_domain="move"))
        assert_array_equal(closed.losses(0, u).upper, 0)
        down = Pbe2(grid, growth=Growth2(*(-rate for rate in rates), order=1))
        first = np.sum((u * grid.areas).take(0, axis)) / width
        assert_allclose(down.losses(0, u).lower, first * np.array(rates))
    nuclei = Pbe2(grid, growth=Growth2(1, 1, lambda t, y: t * y[0]))
    rates = nuclei.rhs(3, np.zeros(grid.shape), 2) * grid.areas
    assert_allclose(rates[0, 0], 6)
    assert np.count_nonzero(rates) == 1


def test_source_and_flow():
    """The rates are the definitions in the documentation."""
    grid = example()
    u = exponential(grid)
    inlet = grid.cell_averages(lambda x1, x2: x1 * np.exp(-x2))
    pbe = Pbe2(
        grid,
        source=[Source2(1.0), Source2(lambda x1, x2, t, y: t * x1 * np.exp(-x2))],
        flow=Flow2(
            lambda t, y: y[0], 3, 1, Invariant(lambda x1, x2: x1 * np.exp(-x2)), 0.5
        ),
    )
    expected = 1 + 2 * inlet + (3 * inlet - u - 0.5 * u) / 4
    assert_allclose(pbe.rhs(2, u, [4]), expected, rtol=1e-12)


def test_shapes():
    """`u` can be a vector; the result has the same shape."""
    grid = example()
    u = exponential(grid)
    pbe = all_terms(grid)
    rates = pbe.rhs(1, u, [1])
    assert rates.shape == grid.shape
    vector = pbe.rhs(1, u.ravel(), [1])
    assert vector.shape == (grid.ncells,)
    assert_array_equal(vector, rates.ravel())
    assert_array_equal(pbe.rhs(1, u.tolist(), [1]), rates)
    assert_array_equal(pbe.rhs(1, np.asfortranarray(u), [1]), rates)
    for name in ("rhs", "jacobian", "approximate_jacobian", "losses"):
        with pytest.raises(ValueError, match="`u` must have the shape of the grid"):
            getattr(pbe, name)(1, u.T, [1])


def test_jacobian():
    """The exact Jacobian is that of finite differences; the other one is sparse."""
    grid = example()
    u = exponential(grid)
    pbe = all_terms(grid)
    exact = pbe.jacobian(1, u, [1])
    assert isinstance(exact, csc_array)
    assert exact.shape == (grid.ncells, grid.ncells)
    direction = u.ravel() * np.cos(np.arange(grid.ncells))
    step = 1e-5
    upper, lower = (pbe.rhs(1, u.ravel() + s * direction, [1]) for s in (step, -step))
    expected = (upper - lower) / (2 * step)
    assert_allclose(exact @ direction, expected, atol=1e-7 * np.abs(expected).max())
    approximate = pbe.approximate_jacobian(1, u.ravel(), [1])
    assert approximate.nnz < 0.5 * grid.ncells**2

    linear = Pbe2(grid, breakage=Breakage2(1.0, HALVES))
    matrix = linear.jacobian(0, u)
    assert_allclose(matrix @ u.ravel(), linear.rhs(0, u.ravel()), atol=1e-14)
    assert_allclose(linear.approximate_jacobian(0, u).toarray(), matrix.toarray())


def test_scipy_is_optional():
    """SciPy is only imported for the Jacobians."""
    code = "import sys, pbelib; assert 'scipy' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_exceptions():
    """The exceptions of functions are not changed."""
    grid = example()
    u = exponential(grid)
    error = RuntimeError("mine")

    def fail(*arguments):
        raise error

    everywhere = ("rhs", "jacobian", "losses")
    sticking = kernels.sticking(kernels.total(fail), (1, 1, 1))
    # The others do not need the rates that do not depend on the number density
    cases: list[tuple[dict[str, Any], tuple[str, ...]]] = [
        ({"aggregation": Aggregation2(fail)}, everywhere),
        ({"aggregation": Aggregation2(sticking)}, everywhere),
        ({"breakage": Breakage2(fail, HALVES)}, everywhere),
        ({"breakage": Breakage2(1.0, fail)}, everywhere),
        ({"growth": Growth2(fail, 0)}, everywhere),
        ({"growth": Growth2(0, fail)}, everywhere),
        ({"growth": Growth2(0, 0, fail)}, ("rhs",)),
        ({"source": Source2(fail)}, ("rhs",)),
        ({"flow": Flow2(fail)}, ("rhs", "jacobian")),
        ({"flow": Flow2(1, 1, inlet=fail)}, ("rhs",)),
    ]
    for term, names in cases:
        pbe = Pbe2(grid, **term)
        for name in names:
            with pytest.raises(RuntimeError) as info:
                getattr(pbe, name)(0, u)
            assert info.value is error, (term, name)


def untyped(value: Any) -> Any:
    """Hide the type of an invalid argument."""
    return value


def test_errors():
    """Invalid arguments have clear errors."""
    grid = example()
    for frequency, message in (
        (kernels.constant(1), r"kernels.total\(kernels.constant"),
        ("constant", "aggregation frequency must be a function or a number, not str"),
    ):
        with pytest.raises(TypeError, match=message):
            Pbe2(grid, aggregation=Aggregation2(untyped(frequency)))
    with pytest.raises(TypeError, match="use `total` first"):
        kernels.sticking(untyped(kernels.constant(1)), (1, 1, 1))
    for kernel in (kernels.total(1), kernels.sticking(1, (1, 1, 1))):
        # Otherwise, `t` and `y` would be taken as coordinates
        with pytest.raises(TypeError, match="already for two internal coordinates"):
            kernels.total(untyped(kernel))
        with pytest.raises(TypeError, match="for two internal coordinates"):
            Pbe1(grid.x1, aggregation=Aggregation(untyped(kernel)))
    with pytest.raises(TypeError, match=r"Daughters2.same_composition\(Daughters.equal"):
        Pbe2(grid, breakage=Breakage2(1, untyped(Daughters.equal(2))))
    with pytest.raises(TypeError, match="class methods"):
        Daughters2()
    with pytest.raises(TypeError, match="expected Daughters, not Daughters2"):
        Daughters2.same_composition(untyped(HALVES))
    with pytest.raises(ValueError, match="invalid|must"):
        Pbe2(grid, breakage=Breakage2(1, Daughters2.discrete([(0.5, 0.5, 1)])))
    with pytest.raises(TypeError, match="expected Growth2, not Source2"):
        Pbe2(grid, growth=untyped(Source2(1)))
    with pytest.raises(TypeError, match="expected one Flow2, not Source2"):
        Pbe2(grid, flow=untyped(Source2(1)))
    with pytest.raises(TypeError, match="expected Grid2, not Grid1"):
        Pbe2(untyped(grid.x1))
    with pytest.raises(ValueError, match="order"):
        Pbe2(grid, growth=Growth2(1, 1, order=2))
    with pytest.raises(ValueError, match="'discard' or 'move'"):
        Pbe2(grid, growth=Growth2(1, 1, out_of_domain=untyped("keep")))


def test_threads():
    """Several threads can use the same equation."""
    grid = example()
    u = exponential(grid)
    pbe = all_terms(grid)
    times = np.linspace(1, 2, 16)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda t: pbe.rhs(t, u, [1]), times))
    for t, rates in zip(times, results, strict=True):
        assert_array_equal(rates, pbe.rhs(t, u, [1]))
