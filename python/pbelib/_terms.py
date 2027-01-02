"""Terms of the population balance equation."""

import operator
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

from numpy.typing import ArrayLike

from pbelib._functions import (
    FloatArray,
    Invariant,
    PairFunction,
    RateFunction,
    ScalarFunction,
    coordinate_function,
    scalar_function,
)
from pbelib.kernels import Kernel, Kernel2

type OutOfDomain = Literal["discard", "move"]
# Volume fractions and numbers, or a function of the volume fraction
type _DaughtersSpec = list[tuple[float, float]] | tuple[Callable[..., FloatArray]]


def keep(rule: str) -> bool:
    """Convert the rule for particles outside the grid.

    Parameters
    ----------
    rule : str
        Value of `out_of_domain`.

    Returns
    -------
    bool
        Whether the particles stay in the grid.
    """
    if rule not in ("discard", "move"):
        raise ValueError(f"`out_of_domain` must be 'discard' or 'move', not {rule!r}")
    return rule == "move"


def nucleation_function(
    rate: ScalarFunction | None,
) -> tuple[Callable[..., FloatArray], bool] | None:
    """Convert a nucleation rate to a function that also receives the coordinates.

    Parameters
    ----------
    rate : callable, float or None
        Function ``B(t, y)``, or a constant.

    Returns
    -------
    tuple or None
        Result of `coordinate_function`.
    """
    if rate is None:
        return None
    if callable(rate):
        # `t` and `y` are after the coordinates
        return coordinate_function("nucleation rate", lambda *args: rate(*args[-2:]))
    return coordinate_function("nucleation rate", rate)


def flow_rates(
    volume: ScalarFunction,
    inflow: ScalarFunction,
    outflow: ScalarFunction,
    volume_change: ScalarFunction | None,
) -> Callable[[float, FloatArray], tuple[float, float, float, float | None]]:
    """Combine the functions of a flow.

    Parameters
    ----------
    volume, inflow, outflow, volume_change : callable or float
        Functions ``f(t, y)``, or constants. The last one can be None.

    Returns
    -------
    callable
        Function ``f(t, y)`` for the four values.
    """
    volume = scalar_function("volume", volume)
    inflow = scalar_function("inflow", inflow)
    outflow = scalar_function("outflow", outflow)
    change = None
    if volume_change is not None:
        change = scalar_function("volume change", volume_change)

    def rates(t, y):
        flows = volume(t, y), inflow(t, y), outflow(t, y)
        return *flows, None if change is None else change(t, y)

    return rates


@dataclass(frozen=True)
class Aggregation:
    """Aggregation of particles.

    Two particles `x` and `xp` form a particle with the volume ``x**m + xp**m``. The
    method is the fixed pivot method of Kumar and Ramkrishna
    (:doi:`10.1016/0009-2509(96)88489-2`).

    Parameters
    ----------
    frequency : Kernel, callable, Invariant or float
        Aggregation frequency: one of `pbelib.kernels`, a function ``a(x, xp, t, y)``, or
        a constant. It must be symmetric, and is evaluated only for ``x <= xp``. Negative
        values are taken as 0, or are an error if they do not depend on `t` or `y`.
    moment : float, default 1
        Conserved moment `m`: 1 if the internal coordinate is a mass or a volume, and 3 if
        it is a diameter.
    out_of_domain : {'discard', 'move'}
        What happens to particles larger than the grid. They are discarded, or moved to
        the last cell such that the moment is conserved.

    Examples
    --------
    >>> import pbelib
    >>> term = pbelib.Aggregation(pbelib.kernels.sum(0.5))
    >>> term = pbelib.Aggregation(lambda x, xp, t, y: y[0] * (x + xp))
    """

    frequency: Kernel | PairFunction
    moment: float = 1.0
    out_of_domain: OutOfDomain = "discard"

    def _native(self):
        if isinstance(self.frequency, Kernel2):
            raise TypeError("the kernel is for two internal coordinates")
        if isinstance(self.frequency, Kernel):
            frequency = (self.frequency.name, self.frequency.coefficient)
        else:
            frequency = coordinate_function("aggregation frequency", self.frequency)
        return frequency, self.moment, keep(self.out_of_domain)


class Daughters:
    """Fragments formed when a particle breaks, given by their fraction of the volume.

    Use `uniform`, `equal`, `discrete` or `self_similar` to create them. Here, volume
    means the conserved quantity ``x**m``, so that the definitions are the same for any
    internal coordinate. Distributions in terms of the internal coordinate are given
    directly to `Breakage`.
    """

    _native: _DaughtersSpec
    _description: str

    def __init__(self):
        raise TypeError("use one of the class methods, such as `Daughters.uniform()`")

    @classmethod
    def _create(cls, native: _DaughtersSpec, description: str) -> "Daughters":
        daughters = cls.__new__(cls)
        daughters._native = native
        daughters._description = description
        return daughters

    def __repr__(self) -> str:
        return f"Daughters.{self._description}"

    @classmethod
    def uniform(cls) -> "Daughters":
        """Two fragments, where all volume fractions have the same probability.

        This is random scission: ``d(x, xp) = 2/xp`` if `x` is a volume.

        Returns
        -------
        Daughters
            Fragments for `Breakage`.
        """
        return cls._self_similar(lambda z: 2.0, "uniform()")

    @classmethod
    def equal(cls, number: int) -> "Daughters":
        """Create a number of equal fragments.

        Parameters
        ----------
        number : int
            Number of fragments, at least 2.

        Returns
        -------
        Daughters
            Fragments for `Breakage`.
        """
        number = operator.index(number)
        if number < 2:
            raise ValueError(f"`number` must be at least 2, not {number}")
        return cls._create([(1 / number, float(number))], f"equal({number})")

    @classmethod
    def discrete(cls, fragments: Iterable[tuple[float, float]]) -> "Daughters":
        """Create given fragments.

        Parameters
        ----------
        fragments : iterable of tuple
            Pairs of volume fraction and number of fragments. The sum of the products of
            both must be 1.

        Returns
        -------
        Daughters
            Fragments for `Breakage`.

        Examples
        --------
        A small fragment with 1% of the volume, and a large one:

        >>> import pbelib
        >>> erosion = pbelib.Daughters.discrete([(0.01, 1), (0.99, 1)])
        """
        pairs = [(float(z), float(number)) for z, number in fragments]
        return cls._create(pairs, f"discrete({pairs})")

    @classmethod
    def self_similar(cls, density: Callable[[FloatArray], ArrayLike]) -> "Daughters":
        """Continuous distribution of the volume fractions.

        Parameters
        ----------
        density : callable
            Number density ``f(z)`` of the volume fractions, between 0 and 1. It receives
            an array. It must not be negative, and the fragments must have the volume of
            the original particle: the integral of ``z*f(z)`` must be 1, with a tolerance
            of 5% for the numerical integration.

        Returns
        -------
        Daughters
            Fragments for `Breakage`.

        Examples
        --------
        Two fragments, with a parabolic distribution of volumes:

        >>> import pbelib
        >>> parabolic = pbelib.Daughters.self_similar(lambda z: 12 * z * (1 - z))
        """
        return cls._self_similar(density, "self_similar(...)")

    @classmethod
    def _self_similar(cls, density, description: str) -> "Daughters":
        function, _ = coordinate_function("fragments", Invariant(density))
        return cls._create((function,), description)


@dataclass(frozen=True)
class Breakage:
    """Breakage of particles.

    The method is the fixed pivot method of Kumar and Ramkrishna
    (:doi:`10.1016/0009-2509(96)88489-2`).

    Parameters
    ----------
    frequency : callable, Invariant or float
        Breakage frequency: a function ``b(x, t, y)``, or a constant. Negative values are
        taken as 0, or are an error if they do not depend on `t` or `y`.
    daughters : Daughters, callable or Invariant
        Fragments: one of the definitions of `Daughters`, or a function
        ``d(x, xp, t, y)`` for the number density of the fragments `x` of a particle `xp`.
        It is only evaluated for ``0 < x < xp``. The fragments must have the volume of the
        original particle: the integral of ``x**m * d(x, xp)`` must be ``xp**m``.
        Differences up to 5%, due to the numerical integration, are corrected; larger ones
        are an error. Negative values are taken as 0, or are an error if the distribution
        does not depend on `t` or `y`. In that case, use `Invariant`, because it is much
        faster.
    moment : float, default 1
        Conserved moment `m`: 1 if the internal coordinate is a mass or a volume, and 3 if
        it is a diameter.
    out_of_domain : {'discard', 'move'}
        What happens to fragments smaller than the grid. They are discarded, or moved to
        the first cell such that the moment is conserved.

    Examples
    --------
    >>> import pbelib
    >>> term = pbelib.Breakage(lambda x, t, y: y[0] * x, pbelib.Daughters.uniform())
    >>> term = pbelib.Breakage(1.0, pbelib.Invariant(lambda x, xp: 2 / xp))
    """

    frequency: RateFunction
    daughters: Daughters | Invariant | Callable[..., ArrayLike]
    moment: float = 1.0
    out_of_domain: OutOfDomain = "discard"

    def _native(self):
        if isinstance(self.daughters, Daughters):
            daughters = self.daughters._native
        else:
            daughters = coordinate_function("fragments", self.daughters)
        frequency = coordinate_function("breakage frequency", self.frequency)
        return frequency, daughters, self.moment, keep(self.out_of_domain)


@dataclass(frozen=True)
class Growth:
    """Growth of particles, and nucleation at the lower limit of the grid.

    The method is a finite volume method with upwind fluxes and WENO reconstruction
    (:doi:`10.1007/BFb0096355`). No particles enter from outside, except the nuclei.

    Parameters
    ----------
    rate : callable, Invariant or float
        Growth rate ``dx/dt`` of a particle: a function ``g(x, t, y)``, or a constant. It
        can be negative. It is evaluated at the edges of the cells.
    nucleation : callable or float, optional
        Nucleation rate: a function ``B(t, y)``, or a constant. It is the number of
        particles that are formed at the lower limit of the grid, per unit of time and
        volume of the system. They enter the first cell, for any growth rate. Negative
        values of a function are taken as 0.
    order : {5, 3, 1}
        Order of the reconstruction. With order 1 there are no oscillations at all, but
        discontinuities are smeared over many cells.
    out_of_domain : {'discard', 'move'}
        What happens to particles that reach a limit of the grid. They leave the domain,
        or stay in the nearest cell.

    Examples
    --------
    >>> import pbelib
    >>> term = pbelib.Growth(lambda x, t, y: y[0], nucleation=lambda t, y: 3 * y[0])
    """

    rate: RateFunction
    nucleation: ScalarFunction | None = None
    order: int = 5
    out_of_domain: OutOfDomain = "discard"

    def _native(self):
        nucleation = nucleation_function(self.nucleation)
        rate = coordinate_function("growth rate", self.rate)
        return rate, nucleation, self.order, keep(self.out_of_domain)


@dataclass(frozen=True)
class Source:
    """Source of particles that does not depend on their number density.

    Parameters
    ----------
    rate : callable, Invariant or float
        Function ``s(x, t, y)``, or a constant: the number of particles that are formed
        per unit of time, volume of the system, and internal coordinate. It is integrated
        over each cell with 5 points, so it must not be narrower than the cells.

    Examples
    --------
    >>> import numpy as np
    >>> import pbelib
    >>> term = pbelib.Source(lambda x, t, y: y[0] * np.exp(-x))
    """

    rate: RateFunction

    def _native(self):
        return coordinate_function("source rate", self.rate)


@dataclass(frozen=True)
class Flow:
    """Inflow, outflow and change of volume of a well-mixed system.

    The rate of change of the number density `u` is
    ``(inflow * inlet - outflow * u - volume_change * u) / volume``.

    Parameters
    ----------
    volume : callable or float
        Volume of the system: a function ``V(t, y)``, or a constant. It must be positive.
        If it changes, it is usually one of the environment variables `y`.
    inflow : callable or float, default 0
        Volumetric flow rate that enters the system: a function ``q(t, y)``, or a
        constant.
    outflow : callable or float, default 0
        Volumetric flow rate that leaves the system: a function ``q(t, y)``, or a
        constant.
    inlet : callable, Invariant or float, optional
        Number density of the inflow: a function ``u(x, t, y)``, or a constant. By
        default, there are no particles.
    volume_change : callable or float, optional
        Rate of change of the volume: a function ``f(t, y)``, or a constant. By default,
        it is ``inflow - outflow``.

    Examples
    --------
    A tank that is being filled, where the volume is ``y[0]``:

    >>> import numpy as np
    >>> import pbelib
    >>> inlet = pbelib.Invariant(lambda x: np.exp(-x))
    >>> term = pbelib.Flow(lambda t, y: y[0], inflow=0.5, inlet=inlet)
    """

    volume: ScalarFunction
    inflow: ScalarFunction = 0.0
    outflow: ScalarFunction = 0.0
    inlet: RateFunction | None = None
    volume_change: ScalarFunction | None = None

    def _native(self):
        inlet = None
        if self.inlet is not None:
            inlet = coordinate_function("inlet density", self.inlet)
        rates = flow_rates(self.volume, self.inflow, self.outflow, self.volume_change)
        return rates, inlet
