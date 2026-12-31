"""Built-in aggregation frequencies.

They are evaluated without Python, so they are faster than a function. They can also be
called with numbers or arrays.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["Kernel", "brownian", "constant", "product", "shear", "sum"]


def _brownian(x1, x2):
    r1, r2 = np.cbrt(x1), np.cbrt(x2)
    return (r1 + r2) * (1 / r1 + 1 / r2)


_FUNCTIONS: dict[str, Callable] = {
    "constant": lambda x1, x2: np.ones(np.broadcast(x1, x2).shape),
    "sum": lambda x1, x2: x1 + x2,
    "product": lambda x1, x2: x1 * x2,
    "brownian": _brownian,
    "shear": lambda x1, x2: (np.cbrt(x1) + np.cbrt(x2)) ** 3,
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

    def __call__(self, x1: ArrayLike, x2: ArrayLike) -> np.ndarray:
        """Evaluate the frequency.

        Parameters
        ----------
        x1, x2 : array_like
            Internal coordinates of both particles.

        Returns
        -------
        ndarray
            Frequency.
        """
        x1, x2 = np.asarray(x1, dtype=np.float64), np.asarray(x2, dtype=np.float64)
        return np.asarray(self.coefficient * _FUNCTIONS[self.name](x1, x2))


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
    """Sum frequency, ``a = a1 * (x1 + x2)``.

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
    """Product frequency, ``a = a2 * x1 * x2``.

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

    ``a = a0 * (x1**(1/3) + x2**(1/3)) * (x1**(-1/3) + x2**(-1/3))``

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

    ``a = a1 * (x1**(1/3) + x2**(1/3))**3``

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
