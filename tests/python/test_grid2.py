"""Tests of the grid with two internal coordinates."""

import pickle
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pbelib import Grid1, Grid2


def example(**options) -> Grid2:
    """Grid with different coordinates, to find exchanged indices."""
    return Grid2(Grid1.geometric(0, 3, 1.3, 4), Grid1.linear(0, 2, 3), **options)


def test_arrays():
    """All arrays have the shape of the grid, and cannot be changed."""
    grid = example()
    assert (grid.shape, grid.ncells) == ((4, 3), 12)
    assert_array_equal(grid.pivots[0], grid.x1.centers)
    assert_array_equal(grid.pivots[1], grid.x2.centers)
    assert_allclose(grid.areas, np.outer(grid.x1.widths, grid.x2.widths))
    for array in (*grid.pivots, grid.areas):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 1
    assert repr(grid).startswith("<Grid2: shape=(4, 3), x1=<Grid1")


def test_pivots_at_start():
    """The first pivots can be at 0, for each coordinate."""
    grid = example(pivots_at_start=(False, True))
    assert grid.pivots[0][0] == grid.x1.centers[0]
    assert_array_equal(grid.pivots[1], [0, *grid.x2.centers[1:]])
    with pytest.raises(ValueError, match="must start at 0"):
        Grid2(Grid1([1, 2]), Grid1([0, 1]), (True, False))


def test_averages_and_moments():
    """The averages of a linear function are its values at the centers."""
    grid = example()
    u = grid.cell_averages(lambda x1, x2: x1 + 100 * x2)
    p1, p2 = grid.pivots
    assert_allclose(u, p1[:, None] + 100 * p2)
    expected = np.sum(u * grid.areas * p1[:, None] ** 2 * p2**0.5)
    assert_allclose(grid.moment(u, (2, 0.5)), expected)
    # Vectors, and arrays with another order in memory
    assert_allclose(grid.moment(u.ravel(), (2, 0.5)), expected)
    assert_allclose(grid.moment(np.asfortranarray(u), (2, 0.5)), expected)
    assert_allclose(grid.cell_averages(lambda x1, x2: 2), np.full((4, 3), 2))


def test_marginal():
    """A marginal distribution is the integral over the other coordinate."""
    grid = example()
    u = grid.cell_averages(lambda x1, x2: x1 * (1 + x2))
    assert_allclose(grid.marginal(u, "x1"), u @ grid.x2.widths)
    assert_allclose(grid.marginal(u, "x2"), grid.x1.widths @ u)


def test_pure_averages():
    """Pure particles have exactly nothing of the other component."""
    grid = example(pivots_at_start=(True, True))
    for axis, own, other in (("x1", grid.x1, (0, 1)), ("x2", grid.x2, (1, 0))):
        u = grid.pure_averages(axis, lambda x: np.exp(-x))
        assert_allclose(grid.marginal(u, axis), own.cell_averages(lambda x: np.exp(-x)))
        assert np.count_nonzero(u) == own.ncells
        assert grid.moment(u, other) == 0
    with pytest.raises(ValueError, match="pivot"):
        example().pure_averages("x1", lambda x: 1)


def test_equality():
    """Grids are equal if they have the same cells and pivots; copies are equal."""
    grid = example(pivots_at_start=(True, False))
    for copy in (
        pickle.loads(pickle.dumps(grid)),
        example(pivots_at_start=(True, False)),
    ):
        assert copy == grid
        assert hash(copy) == hash(grid)
        assert_array_equal(copy.pivots[0], grid.pivots[0])
    assert grid != example()
    assert grid != Grid2(grid.x2, grid.x1)
    assert grid != grid.x1


def test_errors():
    """Invalid arguments have clear errors, and exceptions are not changed."""
    grid = example()
    axis: Any = "x3"
    with pytest.raises(ValueError, match="'x1' or 'x2', not 'x3'"):
        grid.marginal(np.zeros((4, 3)), axis)
    for u in (np.zeros((3, 4)), np.zeros(11), 0.0, np.zeros((12, 1))):
        with pytest.raises(ValueError, match=r"`u` must have the shape of the grid"):
            grid.moment(u, (0, 0))
    edges: Any = [0, 1]
    with pytest.raises(TypeError, match="expected Grid1, not list"):
        Grid2(edges, grid.x2)
    with pytest.raises(ValueError, match=r"must return an array with shape \(300,\)"):
        grid.cell_averages(lambda x1, x2: np.zeros(3))
    error = RuntimeError("mine")

    def fail(*arguments):
        raise error

    for call in (
        lambda: grid.cell_averages(fail),
        lambda: example(pivots_at_start=(True, True)).pure_averages("x1", fail),
    ):
        with pytest.raises(RuntimeError) as info:
            call()
        assert info.value is error
