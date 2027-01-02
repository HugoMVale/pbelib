"""Parts of the equations that do not depend on the number of internal coordinates."""

from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from pbelib import _core
from pbelib._functions import FloatArray, environment, results, vector

type Method = Literal["bdf", "tsit45"]
type StopReason = Literal["completed", "condition"]
# Function of the time, the number density and the environment
type Derivatives = Callable[[float, FloatArray, FloatArray], ArrayLike]
type Condition = Callable[[float, FloatArray, FloatArray], float]


class Statistics(NamedTuple):
    """Work done by the solver."""

    steps: int
    """Number of steps."""
    rhs_evaluations: int
    """Number of evaluations of the right-hand side, also for finite differences."""
    jacobian_evaluations: int
    """Number of evaluations of the Jacobian."""


def native_terms(terms, kind: type) -> list:
    """Convert terms to the form of the native module.

    Parameters
    ----------
    terms : object
        One term, several terms or None.
    kind : type
        Class of the terms.

    Returns
    -------
    list
        Arguments for the native module.
    """
    if terms is None:
        terms = []
    elif not isinstance(terms, Iterable):
        terms = [terms]
    terms = list(terms)
    for term in terms:
        if not isinstance(term, kind):
            raise TypeError(f"expected {kind.__name__}, not {type(term).__name__}")
    return [term._native() for term in terms]


def native_flow(flow, kind: type):
    """Convert the flow to the form of the native module.

    Parameters
    ----------
    flow : object
        Flow or None.
    kind : type
        Class of the flow.

    Returns
    -------
    tuple or None
        Argument for the native module.
    """
    if flow is None:
        return None
    if not isinstance(flow, kind):
        raise TypeError(f"expected one {kind.__name__}, not {type(flow).__name__}")
    return flow._native()


class Pool[T]:
    """Native objects of one equation.

    A native object can only do one calculation at a time. Another one is needed for
    several threads, or if a function given to `solve` uses the same equation.

    Parameters
    ----------
    create : callable
        Function that creates a native object.
    """

    def __init__(self, create: Callable[[], T]):
        self._create = create
        # The first one is created now, to find errors
        self._free = [create()]

    @contextmanager
    def use(self) -> Generator[T]:
        """Give a native object that is not in use.

        Yields
        ------
        object
            Native object.
        """
        try:
            native = self._free.pop()
        except IndexError:
            native = self._create()
        try:
            yield native
        finally:
            self._free.append(native)


def solve_arguments(
    shape: tuple[int, ...],
    tspan: tuple[float, float],
    u0: FloatArray,
    *,
    y0: ArrayLike | None,
    dydt: Derivatives | None,
    t_eval: ArrayLike | None,
    stop: Condition | None,
    method: Method,
    rtol: float,
    atol_u: float | None,
    atol_y: ArrayLike | None,
    max_steps: int,
) -> _core.SolveArguments:
    """Convert the arguments of `solve` to those of the native module.

    Parameters
    ----------
    shape : tuple of int
        Shape of the number density for the functions of the user.
    tspan : tuple of float
        Initial and final time.
    u0 : ndarray
        Initial number density, as a vector.
    y0, dydt, t_eval, stop, method, rtol, atol_u, atol_y, max_steps
        Arguments of `solve`.

    Returns
    -------
    SolveArguments
        Arguments.
    """
    if method not in ("bdf", "tsit45"):
        raise ValueError(f"`method` must be 'bdf' or 'tsit45', not {method!r}")
    start, end = tspan

    derivatives = None
    if dydt is not None:

        def derivatives(t, u, y):
            values = dydt(t, u.reshape(shape), y)
            # A number is only clear if there is one variable
            if values is not None and np.ndim(values) == 0 and len(y) > 1:
                raise ValueError(f"`dydt` must return {len(y)} values, not a number")
            return results("derivatives of y", values, y.shape)

    condition = None
    if stop is not None:

        def condition(t, u, y):
            value = stop(t, u.reshape(shape), y)
            if np.asarray(value).dtype == np.bool_:
                raise TypeError(
                    "`stop` must return a number that changes sign, not a Boolean; "
                    "for example, `t - 5` instead of `t > 5`"
                )
            return value

    return _core.SolveArguments(
        (start, end),
        u0,
        environment(y0, "y0"),
        derivatives,
        None if t_eval is None else vector("t_eval", t_eval),
        condition,
        method == "tsit45",
        rtol,
        atol_u,
        None if atol_y is None else environment(atol_y, "atol_y"),
        max_steps,
    )


class SolutionData(NamedTuple):
    """Arrays of a solution, with the time as first dimension."""

    t: FloatArray
    u: FloatArray
    y: FloatArray
    losses: FloatArray
    stop_reason: StopReason
    statistics: Statistics


def solution_data(shape: tuple[int, ...], nlosses: int, data: tuple) -> SolutionData:
    """Convert the result of the native module.

    Parameters
    ----------
    shape : tuple of int
        Shape of the number density for one time.
    nlosses : int
        Number of values of the losses for one time.
    data : tuple
        Result of `solve` of the native module.

    Returns
    -------
    SolutionData
        Arrays.
    """
    t, u, y, losses, condition, statistics = data
    return SolutionData(
        t=t,
        u=u.reshape(len(t), *shape),
        y=y.reshape(len(t), -1) if len(y) else np.zeros((len(t), 0)),
        losses=losses.reshape(len(t), nlosses),
        stop_reason="condition" if condition else "completed",
        statistics=Statistics(*statistics),
    )
