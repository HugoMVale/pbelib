"""Tests of the grids."""

import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pbelib import Grid1


def test_constructors():
    """All constructors give the expected edges."""
    assert_allclose(Grid1.linear(0, 3, 3).edges, [0, 1, 2, 3])
    assert_allclose(Grid1.bilinear(0, 2, 12, (2, 1)).edges, [0, 1, 2, 12])
    assert_allclose(Grid1.logarithmic(1, 1000, 3).edges, [1, 10, 100, 1000])
    assert_allclose(Grid1.geometric(0, 7, 2, 3).edges, [0, 1, 3, 7])
    grid = Grid1([0, 1, 4])
    assert_array_equal(grid.edges, [0, 1, 4])
    assert_array_equal(grid.centers, [0.5, 2.5])
    assert_array_equal(grid.widths, [1, 3])
    assert grid.ncells == 2
    assert repr(grid) == "<Grid1: ncells=2, xmin=0, xmax=4>"


def test_arrays_are_read_only():
    """The arrays cannot be changed, because the native grid would not change."""
    grid = Grid1.linear(0, 1, 2)
    for array in (grid.edges, grid.centers, grid.widths):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 5.0


def test_equality_and_pickle():
    """Grids are compared by their edges, and can be sent to other processes."""
    grid = Grid1.linear(0, 1, 7)
    copy = pickle.loads(pickle.dumps(grid))
    assert copy == grid
    assert hash(copy) == hash(grid)
    assert_array_equal(copy.centers, grid.centers)
    assert grid != Grid1.linear(0, 1, 8)
    assert grid != "grid"
    assert hash(Grid1([-0.0, 1])) == hash(Grid1([0.0, 1]))


def test_averages_and_moments():
    """The averages are exact for polynomials, and moments use the centers."""
    grid = Grid1([0, 1, 3])
    calls = []

    def cubic(x):
        calls.append(x.shape)
        return x**3

    assert_allclose(grid.cell_averages(cubic), [1 / 4, 10], rtol=1e-14)
    assert calls == [(10,)]
    assert_array_equal(grid.cell_averages(lambda x: 2), [2, 2])
    assert_allclose(grid.moment([3, 5], 2), 3 * 0.5**2 + 5 * 2 * 2**2)
    # Not contiguous, and integers
    assert grid.moment(np.array([[3, 0], [5, 0]])[:, 0], 0) == 13


def test_errors():
    """Invalid arguments are errors, and exceptions of the function are not changed."""
    with pytest.raises(ValueError, match="edges"):
        Grid1([0, 2, 1])
    with pytest.raises(ValueError, match="one dimension"):
        Grid1([[0, 1]])
    with pytest.raises(ValueError, match="xmin"):
        Grid1.logarithmic(0, 1, 5)
    for ncells in (0, -1):
        for create in (
            lambda n: Grid1.linear(0, 1, n),
            lambda n: Grid1.bilinear(0, 1, 2, (2, n)),
            lambda n: Grid1.logarithmic(1, 2, n),
            lambda n: Grid1.geometric(0, 1, 1.1, n),
        ):
            with pytest.raises(ValueError, match="ncells"):
                create(ncells)
    grid = Grid1.linear(0, 1, 2)
    with pytest.raises(ValueError, match="2"):
        grid.moment([1, 2, 3], 0)
    with pytest.raises(
        ValueError, match="number density must return an array with shape"
    ):
        grid.cell_averages(lambda x: x[:3])
    with pytest.raises(ValueError, match="cell averages"):
        grid.cell_averages(lambda x: np.nan)
    error = KeyError("mine")

    def fail(x):
        raise error

    with pytest.raises(KeyError) as info:
        grid.cell_averages(fail)
    assert info.value is error
