from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

type _Array = NDArray[np.float64]
type _Function = Callable[..., object]
# Function, and whether it does not depend on t or y
type _Rate = tuple[_Function, bool]
# Name and coefficient of a kernel, or function
type _Pair = tuple[str, float] | tuple[_Function, bool]
# Volume fractions and numbers, function of the volume fraction, or function
type _Daughters = (
    Sequence[tuple[float, float]] | tuple[_Function] | tuple[_Function, bool]
)

__version__: str

class IntegrationError(RuntimeError): ...

class Grid1:
    @staticmethod
    def from_edges(edges: _Array) -> Grid1: ...
    @staticmethod
    def linear(xmin: float, xmax: float, ncells: int) -> Grid1: ...
    @staticmethod
    def bilinear(
        xmin: float, xcross: float, xmax: float, ncells: tuple[int, int]
    ) -> Grid1: ...
    @staticmethod
    def logarithmic(xmin: float, xmax: float, ncells: int) -> Grid1: ...
    @staticmethod
    def geometric(xmin: float, xmax: float, ratio: float, ncells: int) -> Grid1: ...
    def edges(self) -> _Array: ...
    def centers(self) -> _Array: ...
    def widths(self) -> _Array: ...
    def cell_averages(self, function: _Rate) -> _Array: ...
    def moment(self, u: _Array, order: float) -> float: ...

class Pbe1:
    # The last value of each tuple is whether particles stay in the nearest cell
    def __init__(
        self,
        grid: Grid1,
        aggregation: Sequence[tuple[_Pair, float, bool]],
        breakage: Sequence[tuple[_Rate, _Daughters, float, bool]],
        growth: Sequence[tuple[_Rate, _Rate | None, int, bool]],
        source: Sequence[_Rate],
        flow: tuple[_Function, _Rate | None] | None,
    ) -> None: ...
    def rhs(self, t: float, u: _Array, y: _Array) -> _Array: ...
    def jacobian(self, t: float, u: _Array, y: _Array) -> _Array: ...
    def losses(self, t: float, u: _Array, y: _Array) -> list[float]: ...
    def solve(
        self,
        tspan: tuple[float, float],
        u0: _Array,
        y0: _Array,
        dydt: _Function | None,
        t_eval: _Array | None,
        stop: _Function | None,
        explicit: bool,
        rtol: float,
        atol_u: float | None,
        atol_y: _Array | None,
        max_steps: int,
    ) -> tuple[_Array, _Array, _Array, _Array, bool, list[int]]: ...
