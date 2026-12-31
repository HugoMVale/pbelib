"""Grids for the internal coordinate."""

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike

from pbelib import _core
from pbelib._functions import FloatArray, Invariant, coordinate_function, vector


class Grid1:
    """Grid with one internal coordinate, divided into adjacent cells.

    Other grids are created with `linear`, `bilinear`, `logarithmic` and `geometric`.

    Parameters
    ----------
    edges : array_like
        Edges of the cells, strictly increasing. There is one more than cells.

    Examples
    --------
    >>> import pbelib
    >>> grid = pbelib.Grid1.linear(0, 10, 5)
    >>> grid.centers
    array([1., 3., 5., 7., 9.])
    """

    def __init__(self, edges: ArrayLike):
        self._set(_core.Grid1.from_edges(vector("edges", edges)))

    def _set(self, native: _core.Grid1) -> None:
        self._native = native
        self._edges = native.edges()
        self._centers = native.centers()
        self._widths = native.widths()
        for array in (self._edges, self._centers, self._widths):
            array.flags.writeable = False

    @classmethod
    def _from_native(cls, native: _core.Grid1) -> "Grid1":
        grid = cls.__new__(cls)
        grid._set(native)
        return grid

    @classmethod
    def linear(cls, xmin: float, xmax: float, ncells: int) -> "Grid1":
        """Create a grid with cells of equal width.

        Parameters
        ----------
        xmin, xmax : float
            Limits of the grid.
        ncells : int
            Number of cells.

        Returns
        -------
        Grid1
            Grid.
        """
        return cls._from_native(_core.Grid1.linear(xmin, xmax, ncells))

    @classmethod
    def bilinear(
        cls, xmin: float, xcross: float, xmax: float, ncells: tuple[int, int]
    ) -> "Grid1":
        """Create a grid with two linear parts.

        Parameters
        ----------
        xmin, xcross, xmax : float
            Limits of the parts.
        ncells : tuple of int
            Number of cells of each part.

        Returns
        -------
        Grid1
            Grid.
        """
        return cls._from_native(_core.Grid1.bilinear(xmin, xcross, xmax, ncells))

    @classmethod
    def logarithmic(cls, xmin: float, xmax: float, ncells: int) -> "Grid1":
        """Create a grid with cells of equal width in terms of ``log(x)``.

        Parameters
        ----------
        xmin, xmax : float
            Limits of the grid; `xmin` must be positive.
        ncells : int
            Number of cells.

        Returns
        -------
        Grid1
            Grid.
        """
        return cls._from_native(_core.Grid1.logarithmic(xmin, xmax, ncells))

    @classmethod
    def geometric(cls, xmin: float, xmax: float, ratio: float, ncells: int) -> "Grid1":
        """Create a grid where each cell is `ratio` times wider than the previous one.

        Parameters
        ----------
        xmin, xmax : float
            Limits of the grid.
        ratio : float
            Ratio of the widths, positive.
        ncells : int
            Number of cells.

        Returns
        -------
        Grid1
            Grid.
        """
        return cls._from_native(_core.Grid1.geometric(xmin, xmax, ratio, ncells))

    @property
    def ncells(self) -> int:
        """Number of cells."""
        return len(self._centers)

    @property
    def edges(self) -> FloatArray:
        """Edges of the cells (read-only)."""
        return self._edges

    @property
    def centers(self) -> FloatArray:
        """Centers of the cells (read-only)."""
        return self._centers

    @property
    def widths(self) -> FloatArray:
        """Widths of the cells (read-only)."""
        return self._widths

    def cell_averages(self, function: Callable[[FloatArray], ArrayLike]) -> FloatArray:
        """Average of a function over each cell, by quadrature with 5 points.

        This converts an initial number density to the state vector `u`. If the function
        has discontinuities, place them at edges of the grid; otherwise the averages of
        those cells are inaccurate.

        Parameters
        ----------
        function : callable
            Function ``f(x)``. It receives an array and must return an array with the same
            shape, or a number.

        Returns
        -------
        ndarray
            Averages.

        Examples
        --------
        >>> import pbelib
        >>> pbelib.Grid1.linear(0, 2, 2).cell_averages(lambda x: 2 * x)
        array([1., 3.])
        """
        converted = coordinate_function("number density", Invariant(function))
        return self._native.cell_averages(converted)

    def moment(self, u: ArrayLike, order: float) -> float:
        """Moment of a number density, ``sum(u * widths * centers**order)``.

        The particles of a cell are taken to be at its center. For this definition,
        aggregation and breakage are exactly conservative.

        Parameters
        ----------
        u : array_like
            Cell averages of the number density.
        order : float
            Order of the moment. The moment of order 0 is the number of particles.

        Returns
        -------
        float
            Moment.
        """
        return self._native.moment(vector("u", u), order)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Grid1):
            return NotImplemented
        return np.array_equal(self._edges, other._edges)

    def __hash__(self) -> int:
        # The sum converts -0.0 to 0.0, which is equal
        return hash((self._edges + 0.0).tobytes())

    def __reduce__(self):
        return (type(self), (self._edges,))

    def __repr__(self) -> str:
        limits = f"xmin={self._edges[0]:g}, xmax={self._edges[-1]:g}"
        return f"<Grid1: ncells={self.ncells}, {limits}>"
