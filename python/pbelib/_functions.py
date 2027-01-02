"""Functions of the user: conversion to the form that the native module needs."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

type FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Invariant:
    """Function that depends only on the internal coordinates, and not on `t` or `y`.

    It is evaluated only once, which makes the calculation faster.

    Parameters
    ----------
    function : callable
        Function ``f(x)``, or ``f(x, xp)`` for the aggregation frequency and the
        distribution of fragments. With two internal coordinates, ``f(x1, x2)`` or
        ``f(x1, x2, xp1, xp2)``. The arguments are arrays with the same shape. It must
        return an array with that shape, or a number.

    Examples
    --------
    >>> import pbelib
    >>> growth = pbelib.Growth(pbelib.Invariant(lambda x: 0.1 * x))
    """

    function: Callable[..., ArrayLike]


type RateFunction = (
    float | Invariant | Callable[[FloatArray, float, FloatArray], ArrayLike]
)
type PairFunction = (
    float | Invariant | Callable[[FloatArray, FloatArray, float, FloatArray], ArrayLike]
)
# The same for two internal coordinates
type RateFunction2 = (
    float | Invariant | Callable[[FloatArray, FloatArray, float, FloatArray], ArrayLike]
)
type PairFunction2 = (
    float
    | Invariant
    | Callable[
        [FloatArray, FloatArray, FloatArray, FloatArray, float, FloatArray], ArrayLike
    ]
)
type ScalarFunction = float | Callable[[float, FloatArray], float]


def vector(name: str, values: ArrayLike) -> FloatArray:
    """Convert values to a contiguous vector.

    Parameters
    ----------
    name : str
        Name for the error message.
    values : array_like
        Values with one dimension.

    Returns
    -------
    ndarray
        Vector, which can be the same object as `values`.
    """
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"`{name}` must have one dimension, not {array.ndim}")
    return np.ascontiguousarray(array)


def state(name: str, u: ArrayLike, shape: tuple[int, int]) -> FloatArray:
    """Convert values of the cells of a grid with two coordinates to a vector.

    Parameters
    ----------
    name : str
        Name for the error message.
    u : array_like
        Values with the shape of the grid, or as a vector.
    shape : tuple of int
        Shape of the grid.

    Returns
    -------
    ndarray
        Contiguous vector.
    """
    array = np.asarray(u, dtype=np.float64)
    if array.shape not in (shape, (shape[0] * shape[1],)):
        raise ValueError(
            f"`{name}` must have the shape of the grid, {shape}, or be a vector with the "
            f"same number of elements; its shape is {array.shape}"
        )
    return np.ascontiguousarray(array.reshape(-1))


def environment(y: ArrayLike | None, name: str = "y") -> FloatArray:
    """Convert environment variables to a vector.

    Parameters
    ----------
    y : array_like or None
        Values; None if there are no variables.
    name : str
        Name for the error message.

    Returns
    -------
    ndarray
        Vector. It has one element if `y` is a number.
    """
    return np.zeros(0) if y is None else vector(name, np.atleast_1d(y))


def results(name: str, values: ArrayLike, shape: tuple[int, ...]) -> FloatArray:
    """Check the results of a function of the user.

    Parameters
    ----------
    name : str
        Name of the function for the error message.
    values : array_like
        What the function returned.
    shape : tuple of int
        Shape of the arguments.

    Returns
    -------
    ndarray
        Contiguous array with that shape. A number is repeated.
    """
    if values is None:
        raise TypeError(f"the function for the {name} returned None")
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0:
        return np.full(shape, array)
    if array.shape != shape:
        raise ValueError(
            f"the function for the {name} must return an array with shape {shape}, or a "
            f"number, not an array with shape {array.shape}"
        )
    return np.ascontiguousarray(array)


def number(name: str, value: object) -> float:
    """Convert a constant given instead of a function.

    Parameters
    ----------
    name : str
        Name for the error message.
    value : object
        Value that should be a number.

    Returns
    -------
    float
        The number.
    """
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise TypeError(
            f"the {name} must be a function or a number, not {type(value).__name__}"
        ) from None


def coordinate_function(
    name: str, function: float | Invariant | Callable[..., ArrayLike]
) -> tuple[Callable[..., FloatArray], bool]:
    """Convert a function of the internal coordinates.

    Parameters
    ----------
    name : str
        Name for the error messages.
    function : callable, Invariant or float
        Function ``f(x, t, y)`` or ``f(x, xp, t, y)``, or the same with two coordinates
        for each particle.

    Returns
    -------
    callable
        Function that always receives `t` and `y`, and returns an array.
    bool
        Whether the function does not depend on `t` or `y`.
    """
    if isinstance(function, Invariant):
        inner = function.function

        def invariant(*arguments):
            coordinates = arguments[:-2]
            return results(name, inner(*coordinates), coordinates[0].shape)

        return invariant, True
    if callable(function):

        def general(*arguments):
            return results(name, function(*arguments), arguments[0].shape)

        return general, False
    value = number(name, function)
    return lambda *arguments: np.full(arguments[0].shape, value), True


def scalar_function(
    name: str, function: ScalarFunction
) -> Callable[[float, FloatArray], float]:
    """Convert a function of time and environment.

    Parameters
    ----------
    name : str
        Name for the error messages.
    function : callable or float
        Function ``f(t, y)``.

    Returns
    -------
    callable
        Function ``f(t, y)``.
    """
    if callable(function):
        return function
    value = number(name, function)
    return lambda _t, _y: value
