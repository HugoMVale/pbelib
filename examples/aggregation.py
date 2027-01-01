"""Aggregation: comparison with the analytical solution, and effect of the frequency."""

import matplotlib.pyplot as plt
import numpy as np
import pbelib

BLUES = ["#84b9f3", "#257de0", "#0e3d7e"]
COLORS = ["#257de0", "#f47230", "#00b894"]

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


# Other frequencies, until 10% of the number of particles is left
kernels = {
    "constant": pbelib.kernels.constant(1.0),
    "shear flow": pbelib.kernels.shear(1.0),
    "sum": pbelib.kernels.sum(1.0),
}
wide = pbelib.Grid1.geometric(0, 1e6, ratio=1.1, ncells=180)
final = {}
for name, kernel in kernels.items():
    pbe = pbelib.Pbe1(wide, aggregation=pbelib.Aggregation(kernel))
    final[name] = pbe.solve(
        (0, 1000),
        wide.cell_averages(lambda v: np.exp(-v)),
        stop=lambda t, u, y: wide.moment(u, 0) - 0.1,
        method="tsit45",
    )

# The mass per logarithmic interval of the volume, so that equal areas have equal masses
v = np.geomspace(1e-2, 1e4, 300)
fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
for t, u, color in zip(solution.t, solution.u, BLUES, strict=True):
    left.plot(v, v**2 * exact(v, t), color=color, label=f"t = {t:g}")
    left.plot(grid.centers, grid.centers**2 * u, "o", color=color, markevery=2)
left.set_title("pbelib (points) and exact (lines)")

for (name, result), color in zip(final.items(), COLORS, strict=True):
    right.plot(wide.centers, wide.centers**2 * result.u[-1], color=color, label=name)
right.set_title("Same mean volume, other frequencies")
for ax in (left, right):
    ax.set(xscale="log", xlim=(1e-2, 1e4), xlabel="Volume $v$", ylabel="Mass, $v^2 u$")
    ax.set_ylim(0, None)
    ax.legend()
plt.show()
