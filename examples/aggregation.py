"""Aggregation with a constant frequency, compared with the analytical solution."""

import matplotlib.pyplot as plt
import numpy as np
import pbelib

# One particle per unit of volume of the system, with exponentially distributed volumes
grid = pbelib.Grid1.geometric(0, 1000, ratio=1.1, ncells=100)
u0 = grid.cell_averages(lambda v: np.exp(-v))

aggregation = pbelib.Aggregation(pbelib.kernels.constant(1.0))
pbe = pbelib.Pbe1(grid, aggregation=aggregation)
solution = pbe.solve((0, 50), u0, t_eval=[0, 5, 50], method="tsit45")


def exact(v, t):
    """Solution for a constant frequency of 1."""
    number = 2 / (2 + t)
    return number**2 * np.exp(-number * v)


# The mass per logarithmic interval of the volume, so that equal areas have equal masses
v = np.geomspace(1e-2, 1000, 300)
fig, ax = plt.subplots()
colors = ["#84b9f3", "#257de0", "#0e3d7e"]
for t, u, color in zip(solution.t, solution.u, colors, strict=True):
    ax.plot(v, v**2 * exact(v, t), color=color, label=f"t = {t:g}")
    ax.plot(grid.centers, grid.centers**2 * u, "o", color=color, markevery=2)
ax.set(xscale="log", xlim=(1e-2, 1000), xlabel="Volume $v$", ylabel="$v^2 u$")
ax.set_title("Mass distribution: pbelib (points) and exact (lines)")
ax.legend()
plt.show()
