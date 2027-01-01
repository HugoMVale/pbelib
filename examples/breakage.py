"""Breakage: comparison with the analytical solution, and effect of the fragments."""

import matplotlib.pyplot as plt
import numpy as np
import pbelib

BLUES = ["#84b9f3", "#257de0", "#0e3d7e"]
COLORS = ["#257de0", "#f47230", "#00b894"]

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


# Other fragments, until there are 5 times as many particles
fragments = {
    "random": pbelib.Daughters.uniform(),
    "two halves": pbelib.Daughters.equal(2),
    "erosion, 1% and 99%": pbelib.Daughters.discrete([(0.01, 1), (0.99, 1)]),
}
final = {}
for name, daughters in fragments.items():
    pbe = pbelib.Pbe1(grid, breakage=pbelib.Breakage(frequency, daughters))
    final[name] = pbe.solve((0, 100), u0, stop=lambda t, u, y: grid.moment(u, 0) - 5)

# The mass per logarithmic interval of the volume, so that equal areas have equal masses
v = np.geomspace(1e-3, 50, 300)
fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
for t, u, color in zip(solution.t, solution.u, BLUES, strict=True):
    left.plot(v, v**2 * exact(v, t), color=color, label=f"t = {t:g}")
    left.plot(grid.centers, grid.centers**2 * u, "o", color=color, markevery=2)
left.set_title("pbelib (points) and exact (lines)")

for (name, result), color in zip(final.items(), COLORS, strict=True):
    right.plot(grid.centers, grid.centers**2 * result.u[-1], color=color, label=name)
right.set_title("Same mean volume, other fragments")
for ax in (left, right):
    ax.set(xscale="log", xlim=(1e-3, 50), xlabel="Volume $v$", ylabel="Mass, $v^2 u$")
    ax.set_ylim(0, None)
    ax.legend()
right.set_ylim(0, 0.95)  # Space for the legend
plt.show()
