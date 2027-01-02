"""Terms of the population balance equation with two internal coordinates."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from numpy.typing import ArrayLike

from pbelib._functions import (
    Invariant,
    PairFunction2,
    RateFunction2,
    ScalarFunction,
    coordinate_function,
)
from pbelib._terms import (
    Daughters,
    OutOfDomain,
    _DaughtersSpec,
    flow_rates,
    keep,
    nucleation_function,
)
from pbelib.kernels import Kernel, Kernel2

# Fragments with the composition of the particle, or fractions of both volumes and numbers
type _DaughtersSpec2 = tuple[_DaughtersSpec] | list[tuple[float, float, float]]


def _pair(moments: tuple[float, float]) -> tuple[float, float]:
    first, second = moments
    return first, second


@dataclass(frozen=True)
class Aggregation2:
    """Aggregation of particles with two internal coordinates.

    Two particles ``(x1, x2)`` and ``(xp1, xp2)`` form a particle with the volumes
    ``x1**m1 + xp1**m1`` and ``x2**m2 + xp2**m2``. A new particle is distributed over the
    four nearest pivots, such that the number of particles, both volumes and their product
    are conserved (Vale and McKenna, 2005, :doi:`10.1021/ie050179s`).

    Between the last pivots and the end of the grid, a particle is replaced by a larger
    number of particles with the same composition, as large as the last pivots allow. Both
    volumes are conserved, but not the number. If both coordinates have a pivot at 0,
    particles of the first cell have no mass, and do not aggregate.

    Parameters
    ----------
    frequency : Kernel2, callable, Invariant or float
        Aggregation frequency: `pbelib.kernels.total` or `pbelib.kernels.sticking`, a
        function ``a(x1, x2, xp1, xp2, t, y)``, or a constant. It must be symmetric:
        exchanging both particles does not change it. It is evaluated only for one of both
        orders. Negative values are taken as 0, or are an error if they do not depend on
        `t` or `y`.
    moments : tuple of float, default (1, 1)
        Conserved moments `m1` and `m2`: 1 for coordinates that are amounts, such as the
        masses of two components.
    out_of_domain : {'discard', 'move'}
        What happens to particles larger than the grid in one of the coordinates. They are
        discarded, or replaced by smaller particles with the same composition, such that
        both volumes are conserved.

    Examples
    --------
    >>> import pbelib
    >>> from pbelib import kernels
    >>> term = pbelib.Aggregation2(kernels.total(kernels.brownian(1)))
    >>> term = pbelib.Aggregation2(lambda x1, x2, xp1, xp2, t, y: y[0] * (x1 + xp1))
    """

    frequency: Kernel2 | PairFunction2
    moments: tuple[float, float] = (1.0, 1.0)
    out_of_domain: OutOfDomain = "discard"

    def _native(self):
        frequency = self.frequency
        if isinstance(frequency, Kernel):
            raise TypeError(
                "the kernel is for one internal coordinate; use "
                f"`kernels.total(kernels.{frequency.name}(...))`"
            )
        if isinstance(frequency, Kernel2):
            kernel = frequency.kernel
            native = (kernel.name, kernel.coefficient, frequency.probabilities)
        else:
            native = coordinate_function("aggregation frequency", frequency)
        return native, _pair(self.moments), keep(self.out_of_domain)


class Daughters2:
    """Fragments formed when a particle with two internal coordinates breaks.

    Use `same_composition` or `discrete` to create them. Here, the volumes of a particle
    are both conserved quantities, ``x1**m1`` and ``x2**m2``. Distributions in terms of
    the internal coordinates are given directly to `Breakage2`.
    """

    _native: _DaughtersSpec2
    _description: str

    def __init__(self):
        raise TypeError("use one of the class methods, such as `Daughters2.discrete()`")

    @classmethod
    def _create(cls, native: _DaughtersSpec2, description: str) -> "Daughters2":
        daughters = cls.__new__(cls)
        daughters._native = native
        daughters._description = description
        return daughters

    def __repr__(self) -> str:
        return f"Daughters2.{self._description}"

    @classmethod
    def same_composition(cls, daughters: Daughters) -> "Daughters2":
        """Create fragments with the composition of the original particle.

        Parameters
        ----------
        daughters : Daughters
            Fragments given by their fraction of the volume. Each of them has this
            fraction of both volumes.

        Returns
        -------
        Daughters2
            Fragments for `Breakage2`.

        Examples
        --------
        >>> import pbelib
        >>> pbelib.Daughters2.same_composition(pbelib.Daughters.equal(2))
        Daughters2.same_composition(Daughters.equal(2))
        """
        if not isinstance(daughters, Daughters):
            raise TypeError(f"expected Daughters, not {type(daughters).__name__}")
        return cls._create((daughters._native,), f"same_composition({daughters})")

    @classmethod
    def discrete(cls, fragments: Iterable[tuple[float, float, float]]) -> "Daughters2":
        """Create given fragments.

        Parameters
        ----------
        fragments : iterable of tuple
            Values ``(z1, z2, number)``, where `z1` and `z2` are the fractions of both
            volumes of the original particle, between 0 and 1. The sums of ``z1 * number``
            and of ``z2 * number`` must be 1. Fragments without any volume, for example
            those with ``z1 = 0`` of a particle with ``x2 = 0``, are ignored.

        Returns
        -------
        Daughters2
            Fragments for `Breakage2`.

        Examples
        --------
        The components separate:

        >>> import pbelib
        >>> separation = pbelib.Daughters2.discrete([(1, 0, 1), (0, 1, 1)])
        """
        values = [(float(z1), float(z2), float(number)) for z1, z2, number in fragments]
        return cls._create(values, f"discrete({values})")


@dataclass(frozen=True)
class Breakage2:
    """Breakage of particles with two internal coordinates.

    A fragment is distributed over the four nearest pivots, such that the number of
    particles, both volumes and their product are conserved (Vale and McKenna, 2005,
    :doi:`10.1021/ie050179s`).

    Fragments between the start of the grid and the first pivot of a coordinate are
    replaced by particles with their average composition at this pivot, which conserves
    both volumes, but not the number. Fragments that are almost pure can then leave the
    domain. If the coordinates are the amounts of two components, use a `Grid2` with
    pivots at 0, which avoids this. Particles of a cell with both pivots at 0 have no
    mass, and do not break.

    Parameters
    ----------
    frequency : callable, Invariant or float
        Breakage frequency: a function ``b(x1, x2, t, y)``, or a constant. Negative values
        are taken as 0, or are an error if they do not depend on `t` or `y`.
    daughters : Daughters2, callable or Invariant
        Fragments: one of the definitions of `Daughters2`, or a function ``d(x1, x2, xp1,
        xp2, t, y)`` for the number density of the fragments ``(x1, x2)`` of a particle
        ``(xp1, xp2)``. It is only evaluated for ``0 < x1 < xp1`` and ``0 < x2 < xp2``.
        The fragments must have both volumes of the original particle: the integral of
        ``x1**m1 * d`` must be ``xp1**m1``, and that of ``x2**m2 * d`` must be
        ``xp2**m2``. Differences up to 5%, due to the numerical integration, are
        corrected; larger ones are an error. Negative values are taken as 0, or are an
        error if the distribution does not depend on `t` or `y`. In that case, use
        `Invariant`, because a grid with 40x40 cells needs about 17 million evaluations. A
        density cannot describe the fragments of pure particles, which are at a pivot at
        0, so it is an error if they break.
    moments : tuple of float, default (1, 1)
        Conserved moments `m1` and `m2`: 1 for coordinates that are amounts, such as the
        masses of two components.
    out_of_domain : {'discard', 'move'}
        What happens to fragments smaller than the grid. They are discarded, or moved to
        the first cells such that both volumes are conserved.

    Examples
    --------
    >>> import pbelib
    >>> halves = pbelib.Daughters2.same_composition(pbelib.Daughters.equal(2))
    >>> term = pbelib.Breakage2(lambda x1, x2, t, y: y[0] * (x1 + x2), halves)

    Two fragments with random and independent amounts of both components:

    >>> random = pbelib.Invariant(lambda x1, x2, xp1, xp2: 2 / (xp1 * xp2))
    >>> term = pbelib.Breakage2(1.0, random)
    """

    frequency: RateFunction2
    daughters: Daughters2 | Invariant | Callable[..., ArrayLike]
    moments: tuple[float, float] = (1.0, 1.0)
    out_of_domain: OutOfDomain = "discard"

    def _native(self):
        if isinstance(self.daughters, Daughters):
            raise TypeError(
                "the fragments are for one internal coordinate; use "
                f"`Daughters2.same_composition({self.daughters})`"
            )
        if isinstance(self.daughters, Daughters2):
            daughters = self.daughters._native
        else:
            daughters = coordinate_function("fragments", self.daughters)
        frequency = coordinate_function("breakage frequency", self.frequency)
        return frequency, daughters, _pair(self.moments), keep(self.out_of_domain)


@dataclass(frozen=True)
class Growth2:
    """Growth of particles with two internal coordinates, and nucleation.

    The method is a finite volume method with upwind fluxes and WENO reconstruction along
    each row and column of cells (:doi:`10.1007/BFb0096355`). No particles enter from
    outside, except the nuclei.

    For smooth distributions on uniform grids, the order is 5 if `rate1` depends only on
    `x1`, and `rate2` only on `x2`. Otherwise it is 2, but with less than about 50 cells
    per coordinate the additional error is small. With nucleation, the widths of adjacent
    cells should differ by less than a factor of 1.5, or `order` be 3.

    Parameters
    ----------
    rate1, rate2 : callable, Invariant or float
        Growth rates ``dx1/dt`` and ``dx2/dt`` of a particle: functions
        ``g(x1, x2, t, y)``, or constants. They can be negative. They are evaluated at
        points on the edges of the cells.
    nucleation : callable or float, optional
        Nucleation rate: a function ``B(t, y)``, or a constant. It is the number of
        particles that are formed at the lower limits of both coordinates, per unit of
        time and volume of the system. They enter the first cell, for any growth rates.
        Negative values of a function are taken as 0. For nuclei with a distribution of
        sizes, use `Source2`.
    order : {5, 3, 1}
        Order of the reconstruction. With order 1 there are no oscillations at all, but
        discontinuities are smeared over many cells.
    out_of_domain : {'discard', 'move'}
        What happens to particles that reach a limit of the grid. They leave the domain,
        or stay in the nearest cell.

    Examples
    --------
    Length and width of crystals, where only the length depends on the environment:

    >>> import pbelib
    >>> term = pbelib.Growth2(lambda x1, x2, t, y: y[0], 0.1, nucleation=3.0)
    """

    rate1: RateFunction2
    rate2: RateFunction2
    nucleation: ScalarFunction | None = None
    order: int = 5
    out_of_domain: OutOfDomain = "discard"

    def _native(self):
        return (
            coordinate_function("growth rate of x1", self.rate1),
            coordinate_function("growth rate of x2", self.rate2),
            nucleation_function(self.nucleation),
            self.order,
            keep(self.out_of_domain),
        )


@dataclass(frozen=True)
class Source2:
    """Source of particles with two internal coordinates.

    It does not depend on the number density of the particles.

    Parameters
    ----------
    rate : callable, Invariant or float
        Function ``s(x1, x2, t, y)``, or a constant: the number of particles that are
        formed per unit of time, volume of the system, and both internal coordinates. It
        is integrated over each cell with 5x5 points, so it must not be narrower than the
        cells.

    Examples
    --------
    >>> import numpy as np
    >>> import pbelib
    >>> term = pbelib.Source2(lambda x1, x2, t, y: y[0] * np.exp(-x1 - x2))
    """

    rate: RateFunction2

    def _native(self):
        return coordinate_function("source rate", self.rate)


@dataclass(frozen=True)
class Flow2:
    """Inflow, outflow and change of volume, for two internal coordinates.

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
        Number density of the inflow: a function ``u(x1, x2, t, y)``, or a constant. By
        default, there are no particles.
    volume_change : callable or float, optional
        Rate of change of the volume: a function ``f(t, y)``, or a constant. By default,
        it is ``inflow - outflow``.

    Examples
    --------
    >>> import numpy as np
    >>> import pbelib
    >>> inlet = pbelib.Invariant(lambda x1, x2: np.exp(-x1 - x2))
    >>> term = pbelib.Flow2(lambda t, y: y[0], inflow=0.5, inlet=inlet)
    """

    volume: ScalarFunction
    inflow: ScalarFunction = 0.0
    outflow: ScalarFunction = 0.0
    inlet: RateFunction2 | None = None
    volume_change: ScalarFunction | None = None

    def _native(self):
        inlet = None
        if self.inlet is not None:
            inlet = coordinate_function("inlet density", self.inlet)
        rates = flow_rates(self.volume, self.inflow, self.outflow, self.volume_change)
        return rates, inlet
