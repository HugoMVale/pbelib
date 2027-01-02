"""Built-in aggregation frequencies.

They are evaluated without Python, so they are faster than a function. They can also be
called with numbers or arrays. For two internal coordinates, use them with `total`, and
with `sticking` if the composition of the particles matters.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import overload

import numpy as np
from numpy.typing import ArrayLike

from pbelib._functions import Invariant, PairFunction, PairFunction2, number, results

__all__ = [
    "Kernel",
    "Kernel2",
    "brownian",
    "constant",
    "product",
    "shear",
    "sticking",
    "sum",
    "total",
]


def _brownian(x, xp):
    r1, r2 = np.cbrt(x), np.cbrt(xp)
    return (r1 + r2) * (1 / r1 + 1 / r2)


_FUNCTIONS: dict[str, Callable] = {
    "constant": lambda x, xp: np.ones(np.broadcast(x, xp).shape),
    "sum": lambda x, xp: x + xp,
    "product": lambda x, xp: x * xp,
    "brownian": _brownian,
    "shear": lambda x, xp: (np.cbrt(x) + np.cbrt(xp)) ** 3,
}


@dataclass(frozen=True)
class Kernel:
    """Built-in aggregation frequency. Use the functions of this module to create it.

    Parameters
    ----------
    name : str
        Name of the function that creates it.
    coefficient : float
        Factor that multiplies the frequency.
    """

    name: str
    coefficient: float

    def __call__(self, x: ArrayLike, xp: ArrayLike) -> np.ndarray:
        """Evaluate the frequency.

        Parameters
        ----------
        x, xp : array_like
            Internal coordinates of both particles.

        Returns
        -------
        ndarray
            Frequency.
        """
        x, xp = np.asarray(x, dtype=np.float64), np.asarray(xp, dtype=np.float64)
        return np.asarray(self.coefficient * _FUNCTIONS[self.name](x, xp))


def constant(a0: float) -> Kernel:
    """Constant frequency, ``a = a0``.

    Parameters
    ----------
    a0 : float
        Frequency.

    Returns
    -------
    Kernel
        Frequency for `Aggregation`.
    """
    return Kernel("constant", float(a0))


def sum(a1: float) -> Kernel:  # noqa: A001
    """Sum frequency, ``a = a1 * (x + xp)``.

    Parameters
    ----------
    a1 : float
        Coefficient.

    Returns
    -------
    Kernel
        Frequency for `Aggregation`.
    """
    return Kernel("sum", float(a1))


def product(a2: float) -> Kernel:
    """Product frequency, ``a = a2 * x * xp``.

    With this frequency, a particle of infinite size appears after a finite time
    (gelation). From then on, mass leaves any finite grid.

    Parameters
    ----------
    a2 : float
        Coefficient.

    Returns
    -------
    Kernel
        Frequency for `Aggregation`.
    """
    return Kernel("product", float(a2))


def brownian(a0: float) -> Kernel:
    """Frequency for Brownian motion in the continuum regime, where `x` is the volume.

    ``a = a0 * (x**(1/3) + xp**(1/3)) * (x**(-1/3) + xp**(-1/3))``

    Parameters
    ----------
    a0 : float
        Coefficient. For particles in a fluid of viscosity `mu`, it is ``2*k*T/(3*mu)``.

    Returns
    -------
    Kernel
        Frequency for `Aggregation`.
    """
    return Kernel("brownian", float(a0))


def shear(a1: float) -> Kernel:
    """Frequency for shear flow, where `x` is the volume.

    ``a = a1 * (x**(1/3) + xp**(1/3))**3``

    Parameters
    ----------
    a1 : float
        Coefficient. For laminar flow with shear rate `G`, it is ``G/pi``.

    Returns
    -------
    Kernel
        Frequency for `Aggregation`.
    """
    return Kernel("shear", float(a1))


def _sticking_probability(probabilities, x1, x2, xp1, xp2):
    e11, e12, e22 = probabilities
    # Products of the amounts of both components in the two particles
    both = (x1 + x2) * (xp1 + xp2)
    return (e11 * x1 * xp1 + e12 * (x1 * xp2 + x2 * xp1) + e22 * x2 * xp2) / both


@dataclass(frozen=True)
class Kernel2:
    """Built-in aggregation frequency for two internal coordinates.

    Use `total` and `sticking` to create it.

    Parameters
    ----------
    kernel : Kernel
        Frequency for the total amounts ``x1 + x2`` and ``xp1 + xp2``.
    probabilities : tuple of float, optional
        Sticking probabilities, see `sticking`.
    """

    kernel: Kernel
    probabilities: tuple[float, float, float] | None = None

    def __call__(
        self, x1: ArrayLike, x2: ArrayLike, xp1: ArrayLike, xp2: ArrayLike
    ) -> np.ndarray:
        """Evaluate the frequency.

        Parameters
        ----------
        x1, x2 : array_like
            Internal coordinates of the first particle.
        xp1, xp2 : array_like
            Internal coordinates of the second particle.

        Returns
        -------
        ndarray
            Frequency.
        """
        x1, x2, xp1, xp2 = (np.asarray(x, dtype=np.float64) for x in (x1, x2, xp1, xp2))
        frequency = self.kernel(x1 + x2, xp1 + xp2)
        if self.probabilities is not None:
            probability = _sticking_probability(self.probabilities, x1, x2, xp1, xp2)
            frequency = np.asarray(frequency * probability)
        return frequency


@overload
def total(kernel: Kernel | float) -> Kernel2: ...
@overload
def total(kernel: PairFunction) -> Kernel2 | PairFunction2: ...
def total(kernel: Kernel | PairFunction) -> Kernel2 | PairFunction2:
    """Apply a frequency for one internal coordinate to the total amounts.

    The frequency is ``a(x1 + x2, xp1 + xp2)``. Use it if the coordinates are the masses
    or the volumes of two components, and the frequency does not depend on the
    composition.

    Parameters
    ----------
    kernel : Kernel, callable, Invariant or float
        Any frequency for `Aggregation`, such as a function ``a(x, xp, t, y)``.

    Returns
    -------
    Kernel2, callable or Invariant
        Frequency for `Aggregation2`.

    Examples
    --------
    >>> import pbelib
    >>> from pbelib import kernels
    >>> kernel = kernels.total(kernels.sum(0.5))
    >>> print(kernel(1, 2, 3, 4))
    5.0
    >>> term = pbelib.Aggregation2(kernel)
    """
    if isinstance(kernel, Kernel):
        return Kernel2(kernel)
    if isinstance(kernel, Kernel2):
        raise TypeError("the kernel is already for two internal coordinates")
    if isinstance(kernel, Invariant):
        function = kernel.function
        return Invariant(lambda x1, x2, xp1, xp2: function(x1 + x2, xp1 + xp2))
    if callable(kernel):
        return lambda x1, x2, xp1, xp2, t, y: kernel(x1 + x2, xp1 + xp2, t, y)
    return Kernel2(constant(number("aggregation frequency", kernel)))


def sticking(
    kernel: Kernel2 | PairFunction2, probabilities: tuple[float, float, float]
) -> Kernel2 | PairFunction2:
    """Multiply a frequency by the probability that two particles stick together.

    It depends on the compositions of the particles (Vale and McKenna, 2005, eq. 15,
    :doi:`10.1021/ie050179s`):

    ``e = e11*f1*fp1 + e12*(f1*fp2 + f2*fp1) + e22*f2*fp2``

    Here, ``f1 = x1/(x1 + x2)`` and ``f2 = x2/(x1 + x2)`` are the fractions of both
    components in a particle.

    Parameters
    ----------
    kernel : Kernel2, callable, Invariant or float
        Any frequency for `Aggregation2`, such as the result of `total`.
    probabilities : tuple of float
        Values ``(e11, e12, e22)`` for two particles that are pure: both of the first
        component, one of each, and both of the second one.

    Returns
    -------
    Kernel2, callable or Invariant
        Frequency for `Aggregation2`.

    Examples
    --------
    >>> import pbelib
    >>> from pbelib import kernels
    >>> kernel = kernels.sticking(kernels.total(kernels.brownian(1)), (0.8, 0.6, 0.1))
    >>> print(kernel(1, 0, 0, 1))
    2.4
    >>> term = pbelib.Aggregation2(kernel)
    """
    e11, e12, e22 = probabilities
    values = (float(e11), float(e12), float(e22))
    if isinstance(kernel, Kernel):
        raise TypeError("the kernel is for one internal coordinate; use `total` first")
    if isinstance(kernel, Kernel2) and kernel.probabilities is None:
        return Kernel2(kernel.kernel, values)

    def multiply(frequency, *x):
        frequency = results("aggregation frequency", frequency, np.shape(x[0]))
        return frequency * _sticking_probability(values, *x)

    if isinstance(kernel, Kernel2 | Invariant):
        function = kernel.function if isinstance(kernel, Invariant) else kernel
        return Invariant(lambda *x: multiply(function(*x), *x))
    if callable(kernel):
        return lambda x1, x2, xp1, xp2, t, y: multiply(
            kernel(x1, x2, xp1, xp2, t, y), x1, x2, xp1, xp2
        )
    return Kernel2(constant(number("aggregation frequency", kernel)), values)
