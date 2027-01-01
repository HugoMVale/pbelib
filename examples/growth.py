"""Growth of distributions with sharp edges, with different orders of the method."""

import matplotlib.pyplot as plt
import numpy as np
import pbelib

COLORS = {1: "#f47230", 5: "#257de0"}
TIME = 6.0

grid = pbelib.Grid1.linear(0, 10, 200)


def initial(x):
    """Rectangle from 0.5 to 1.5, and a narrow peak at 2.5."""
    return np.where((x > 0.5) & (x < 1.5), 1, 0) + np.exp(-(((x - 2.5) / 0.15) ** 2))


def exact(x, t):
    """All particles grow at the rate 1, so the distribution only moves."""
    return initial(x - t)


solutions = {}
for order in COLORS:
    pbe = pbelib.Pbe1(grid, growth=pbelib.Growth(1.0, order=order))
    solutions[order] = pbe.solve(
        (0, TIME), grid.cell_averages(initial), t_eval=[0, TIME], method="tsit45"
    )

fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
x = np.linspace(0, 10, 2001)
ax.fill_between(x, exact(x, 0), color="#e7e7e7", linewidth=0)
ax.fill_between(x, exact(x, TIME), color="#c2c2c2", linewidth=0, label="exact")
for order, solution in solutions.items():
    label = f"order {order}"
    ax.plot(grid.centers, solution.u[-1], color=COLORS[order], label=label)
ax.text(1.0, 1.04, "t = 0", ha="center")
ax.text(1.0 + TIME, 1.04, f"t = {TIME:g}", ha="center")
ax.set(xlabel="Size $x$", ylabel="Number density $u$", xlim=(0, 10), ylim=(0, 1.15))
ax.legend(loc="upper center")
plt.show()
