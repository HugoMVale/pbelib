"""Breakage into two random fragments, compared with the analytical solution."""

import matplotlib.pyplot as plt
import numpy as np
import pbelib

# The fragments are small, so the grid is logarithmic
grid = pbelib.Grid1.logarithmic(1e-4, 50, 100)
u0 = grid.cell_averages(lambda v: np.exp(-v))

# Large particles break faster. The frequency does not depend on time
frequency = pbelib.Invariant(lambda v: v)
breakage = pbelib.Breakage(frequency, pbelib.Daughters.uniform())
pbe = pbelib.Pbe1(grid, breakage=breakage)
solution = pbe.solve((0, 20), u0, t_eval=[0, 3, 20])


def exact(v, t):
    """Solution for a frequency equal to the volume, and uniform fragments."""
    return (1 + t) ** 2 * np.exp(-(1 + t) * v)


# The mass per logarithmic interval of the volume, so that equal areas have equal masses
v = np.geomspace(1e-3, 50, 300)
fig, ax = plt.subplots()
colors = ["#84b9f3", "#257de0", "#0e3d7e"]
for t, u, color in zip(solution.t, solution.u, colors, strict=True):
    ax.plot(v, v**2 * exact(v, t), color=color, label=f"t = {t:g}")
    ax.plot(grid.centers, grid.centers**2 * u, "o", color=color, markevery=2)
ax.set(xscale="log", xlim=(1e-3, 50), xlabel="Volume $v$", ylabel="$v^2 u$")
ax.set_title("Mass distribution: pbelib (points) and exact (lines)")
ax.legend()
plt.show()
