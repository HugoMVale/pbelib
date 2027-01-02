"""Grids for two internal coordinates."""

from collections.abc import Callable
from typing import Literal

from numpy.typing import ArrayLike

from pbelib import _core
from pbelib._functions import FloatArray, Invariant, coordinate_function, state
from pbelib._grid import Grid1

type Axis = Literal["x1", "x2"]


def _is_second(axis: str) -> bool:
    if axis not in ("x1", "x2"):
        raise ValueError(f"`axis` must be 'x1' or 'x2', not {axis!r}")
    return axis == "x2"


class Grid2:
    """Grid with two internal coordinates, `x1` and `x2`, divided into rectangular cells.

    The values of the cells are arrays with the shape ``(n1, n2)``, where `n1` and `n2`
    are the numbers of cells of both coordinates: ``u[i, j]`` is the cell `i` of `x1` and
    `j` of `x2`. Vectors with the elements of ``u.ravel()`` are also accepted.

    In aggregation and breakage, all particles of a cell are taken to be at one point, its
    pivot. This is the center of the cell, unless it is changed by `pivots_at_start`.

    Parameters
    ----------
    x1, x2 : Grid1
        Grids of both coordinates.
    pivots_at_start : tuple of bool, default (False, False)
        For each coordinate, whether the pivots of the first cells are at 0 instead of at
        their center. The coordinate must start at 0. Use it if the coordinates are the
        amounts of two components, and there are pure particles. The first cells of `x2`
        then represent particles without the second component, and those formed from two
        of them have exactly none of it either.

    Examples
    --------
    Masses of two components:

    >>> import numpy as np
    >>> import pbelib
    >>> x1, x2 = pbelib.Grid1.linear(0, 20, 40), pbelib.Grid1.linear(0, 30, 50)
    >>> grid = pbelib.Grid2(x1, x2)
    >>> u = grid.cell_averages(lambda x1, x2: np.exp(-x1 - x2))
    >>> u.shape
    (40, 50)
    >>> print(f"{grid.moment(u, (0, 0)):.3f}")
    1.000

    A first cell for pure particles, and then a logarithmic grid:

    >>> axis = pbelib.Grid1([0, *pbelib.Grid1.logarithmic(1e-3, 1e3, 30).edges])
    >>> grid = pbelib.Grid2(axis, axis, pivots_at_start=(True, True))
    """

    def __init__(
        self, x1: Grid1, x2: Grid1, pivots_at_start: tuple[bool, bool] = (False, False)
    ):
        for axis in (x1, x2):
            if not isinstance(axis, Grid1):
                raise TypeError(f"expected Grid1, not {type(axis).__name__}")
        first, second = pivots_at_start
        self._pivots_at_start = (bool(first), bool(second))
        self._native = _core.Grid2(x1._native, x2._native, self._pivots_at_start)
        self._x1, self._x2 = x1, x2
        pivots1, pivots2 = self._native.pivots()
        self._pivots = (pivots1, pivots2)
        self._areas = self._native.areas().reshape(self.shape)
        for array in (pivots1, pivots2, self._areas):
            array.flags.writeable = False

    @property
    def x1(self) -> Grid1:
        """Grid of the first coordinate."""
        return self._x1

    @property
    def x2(self) -> Grid1:
        """Grid of the second coordinate."""
        return self._x2

    @property
    def shape(self) -> tuple[int, int]:
        """Number of cells of each coordinate."""
        return self._x1.ncells, self._x2.ncells

    @property
    def ncells(self) -> int:
        """Number of cells."""
        return self._x1.ncells * self._x2.ncells

    @property
    def pivots(self) -> tuple[FloatArray, FloatArray]:
        """Pivots of both coordinates (read-only).

        The pivot of the cell ``[i, j]`` is ``(pivots[0][i], pivots[1][j])``.
        """
        return self._pivots

    @property
    def areas(self) -> FloatArray:
        """Areas of the cells, with the shape of the grid (read-only)."""
        return self._areas

    def cell_averages(
        self, function: Callable[[FloatArray, FloatArray], ArrayLike]
    ) -> FloatArray:
        """Average of a function over each cell, by quadrature with 5x5 points.

        This converts an initial number density to the state `u`. If the function has
        discontinuities, place them at edges of the grid; otherwise the averages of those
        cells are inaccurate.

        Parameters
        ----------
        function : callable
            Function ``f(x1, x2)``. It receives two arrays with the same shape and must
            return an array with that shape, or a number.

        Returns
        -------
        ndarray, shape (n1, n2)
            Averages.

        Examples
        --------
        >>> import pbelib
        >>> grid = pbelib.Grid2(pbelib.Grid1([0, 2, 4]), pbelib.Grid1([0, 2]))
        >>> grid.cell_averages(lambda x1, x2: 10 * x1 + x2).round(6)
        array([[11.],
               [31.]])
        """
        converted = coordinate_function("number density", Invariant(function))
        return self._native.cell_averages(converted).reshape(self.shape)

    def pure_averages(
        self, axis: Axis, function: Callable[[FloatArray], ArrayLike]
    ) -> FloatArray:
        """Cell averages of pure particles, which have only one of two components.

        All of them are in the first cells of the other coordinate, which must have its
        pivots at 0. To add them to other particles, add the results.

        Parameters
        ----------
        axis : {'x1', 'x2'}
            Coordinate of the component that the particles have.
        function : callable
            Number density ``f(x)`` with respect to the amount of that component. It
            receives an array and must return an array with the same shape, or a number.

        Returns
        -------
        ndarray, shape (n1, n2)
            Averages.

        Examples
        --------
        >>> import numpy as np
        >>> import pbelib
        >>> axis = pbelib.Grid1.linear(0, 20, 50)
        >>> grid = pbelib.Grid2(axis, axis, pivots_at_start=(True, True))
        >>> u = grid.pure_averages("x1", lambda x1: np.exp(-x1))
        >>> print(f"{grid.moment(u, (0, 0)):.3f} {grid.moment(u, (0, 1)):.3f}")
        1.000 0.000
        """
        converted = coordinate_function("number density", Invariant(function))
        averages = self._native.pure_averages(_is_second(axis), converted)
        return averages.reshape(self.shape)

    def marginal(self, u: ArrayLike, axis: Axis) -> FloatArray:
        """Distribution of all particles with respect to one coordinate only.

        Parameters
        ----------
        u : array_like
            Cell averages of the number density.
        axis : {'x1', 'x2'}
            Coordinate that remains. The density is integrated over the other one.

        Returns
        -------
        ndarray
            Averages over the cells of the grid of that coordinate, `x1` or `x2`.
        """
        return self._native.marginal(state("u", u, self.shape), _is_second(axis))

    def moment(self, u: ArrayLike, orders: tuple[float, float]) -> float:
        """Moment of a number density, ``sum(u * areas * p1**orders[0] * p2**orders[1])``.

        Here, `p1` and `p2` are the pivots of the cells. For this definition, aggregation
        and breakage are exactly conservative.

        Parameters
        ----------
        u : array_like
            Cell averages of the number density.
        orders : tuple of float
            Order for each coordinate. The moment ``(0, 0)`` is the number of particles.

        Returns
        -------
        float
            Moment.
        """
        order1, order2 = orders
        return self._native.moment(state("u", u, self.shape), (order1, order2))

    def _key(self) -> tuple:
        return self._x1, self._x2, self._pivots_at_start

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Grid2):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __reduce__(self):
        return (type(self), self._key())

    def __repr__(self) -> str:
        return f"<Grid2: shape={self.shape}, x1={self._x1}, x2={self._x2}>"
