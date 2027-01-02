"""Aggregation of particles with two components: how fast they mix."""

import matplotlib.pyplot as plt
import numpy as np
import pbelib
from pbelib import kernels

# The first cells of both coordinates have their pivots at 0, for pure particles
axis = pbelib.Grid1([0, *pbelib.Grid1.logarithmic(1e-2, 200, 40).edges])
grid = pbelib.Grid2(axis, axis, pivots_at_start=(True, True))

# At the start, half of the particles are pure A, and the others pure B
u0 = grid.pure_averages("x1", lambda a: 0.5 * np.exp(-a))
u0 += grid.pure_averages("x2", lambda b: 0.5 * np.exp(-b))
# Particles in this cell would have no mass
u0[0, 0] = 0

# The same collisions, but not all of them are successful
constant = kernels.total(kernels.constant(1.0))
cases = {
    "all collisions stick": constant,
    "A and B attract": kernels.sticking(constant, (0.1, 1.0, 0.1)),
    "A and B repel": kernels.sticking(constant, (1.0, 0.1, 1.0)),
}
COLORS = ["#257de0", "#00b894", "#f47230"]

# Until 10% of the number of particles is left
solutions = {}
for name, kernel in cases.items():
    pbe = pbelib.Pbe2(grid, aggregation=pbelib.Aggregation2(kernel))
    solutions[name] = pbe.solve(
        (0, 1000),
        u0,
        stop=lambda t, u, y: grid.moment(u, (0, 0)) - 0.1,
        method="tsit45",
    )


def pure_fraction(u):
    """Fraction of the particles that have only one component."""
    numbers = u * grid.areas
    return (numbers[0].sum() + numbers[1:, 0].sum()) / numbers.sum()


def exact(number):
    """Calculate it from the relative number of particles, if all collisions stick."""
    return 2 * number / (1 + number)


fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), layout="constrained")
# The mass per logarithmic interval of both coordinates, without pure particles
a, b = (pivots[1:] for pivots in grid.pivots)
factor = np.outer(a, b) * np.add.outer(a, b)
shown = ["A and B attract", "A and B repel"]
densities = [factor * solutions[name].u[-1][1:, 1:] for name in shown]
style = {"cmap": "Blues", "vmin": 0, "vmax": np.max(densities), "rasterized": True}
for ax, name, density in zip(axes[:2], shown, densities, strict=True):
    ax.pcolormesh(axis.edges[1:], axis.edges[1:], density.T, **style)
    ax.set(xscale="log", yscale="log", xlim=(0.1, 200), ylim=(0.1, 200), aspect="equal")
    ax.set(xlabel="Mass of A", ylabel="Mass of B", title=name)

right = axes[-1]
for (name, solution), color in zip(solutions.items(), COLORS, strict=True):
    number = solution.moment((0, 0)) / solution.moment((0, 0))[0]
    pure = [pure_fraction(u) for u in solution.u]
    right.plot(1 / number, pure, color=color, label=name)
number = np.geomspace(0.1, 1, 12)
right.plot(1 / number, exact(number), "o", color=COLORS[0], label="exact")
right.set(
    xlabel="Mean mass", xlim=(1, 10), ylim=(0, 1), title="Fraction of pure particles"
)
right.legend(fontsize="small")
plt.show()
