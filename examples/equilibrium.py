"""Aggregation and breakage at the same time reach an equilibrium."""

import matplotlib.pyplot as plt
import numpy as np
import pbelib

AGGREGATION = 1.0  # Aggregation frequency, constant
BREAKAGE = 0.5  # Breakage frequency of a particle with a volume of 1

grid = pbelib.Grid1.logarithmic(1e-4, 500, 150)
pbe = pbelib.Pbe1(
    grid,
    aggregation=pbelib.Aggregation(pbelib.kernels.constant(AGGREGATION)),
    breakage=pbelib.Breakage(
        pbelib.Invariant(lambda v: BREAKAGE * v), pbelib.Daughters.uniform()
    ),
)

# Two initial distributions with a total volume of 1, and very different mean volumes
solutions = {}
for name, mean in {"small particles": 0.1, "large particles": 10.0}.items():
    u0 = grid.cell_averages(lambda v, mean=mean: np.exp(-v / mean) / mean**2)
    solutions[name] = pbe.solve((0, 10), u0)


def equilibrium(v):
    """Distribution for which both rates are equal, if the total volume is 1."""
    density = 2 * BREAKAGE / AGGREGATION
    return density * np.exp(-np.sqrt(density) * v)


fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
styles = [("#257de0", 6), ("#f47230", 2)]  # Both lines are the same at the end
for (name, solution), (color, width) in zip(solutions.items(), styles, strict=True):
    left.plot(solution.t, solution.moment(0), color=color, label=f"from {name}")
    start, end = grid.centers**2 * solution.u[[0, -1]]
    right.plot(grid.centers, start, ":", color=color)
    right.plot(grid.centers, end, color=color, linewidth=width)
    right.text(grid.centers[start.argmax()], 0.56, "t = 0", ha="center")
v = np.geomspace(1e-3, 100, 25)
right.plot(v, v**2 * equilibrium(v), "o", color="#191919", label="exact equilibrium")
right.text(2, 0.56, "t = 10", ha="center")
left.set(xlabel="Time", ylabel="Number of particles", yscale="log", title="Evolution")
right.set(xlabel="Volume $v$", ylabel="Mass, $v^2 u$", xscale="log", title="Distribution")
right.set(xlim=(1e-3, 100), ylim=(0, 0.7))
left.legend()
right.legend(loc="upper left")
plt.show()
