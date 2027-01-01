"""Batch crystallizer: seeds consume the solute before new crystals are formed."""

import matplotlib.pyplot as plt
import numpy as np
import pbelib

# All quantities are dimensionless. The supersaturation is 1 at the start
SHAPE = 20.0  # Solute in a crystal of size L is SHAPE * L**3
SEED_SIZE = 0.2
COLORS = {0.001: "#f47230", 0.01: "#00b894", 0.1: "#257de0"}

grid = pbelib.Grid1.linear(0, 2.5, 250)
growth = pbelib.Growth(
    lambda size, t, y: y[0],
    nucleation=lambda t, y: y[0] ** 3,
)
pbe = pbelib.Pbe1(grid, growth=growth)


def balance(t, u, y):
    """Consumption of the solute by the growth of the crystals."""
    return -3 * SHAPE * y * grid.moment(u, 2)


# The mass of the seeds, relative to the solute that can crystallize
solutions = {}
for mass in COLORS:
    seeds = grid.cell_averages(lambda x: np.exp(-(((x - SEED_SIZE) / 0.03) ** 2)))
    seeds *= mass / (SHAPE * grid.moment(seeds, 3))
    solutions[mass] = pbe.solve((0, 10), seeds, y0=[1.0], dydt=balance)

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
for mass, solution in solutions.items():
    label = f"{100 * mass:g}% of seeds"
    left.plot(solution.t, solution.y[:, 0], color=COLORS[mass], label=label)
    crystals = SHAPE * grid.centers**3 * solution.u[-1]
    right.plot(grid.centers, crystals, color=COLORS[mass], label=label)
left.set(xlabel="Time", ylabel="Supersaturation", xlim=(0, 2), ylim=(0, None))
left.set_title("Consumption of the solute")
right.set(xlabel="Size $L$", ylabel="Mass per size", xlim=(0, 1.6), ylim=(0, None))
right.set_title("Product")
left.legend()
right.legend()
plt.show()
