"""Batch crystallizer: the supersaturation defines the shape of the crystals."""

import matplotlib.pyplot as plt
import numpy as np
import pbelib

# All quantities are dimensionless
SHAPE = 50.0  # Solute in a crystal of length L and width W is SHAPE * L * W**2
SEED_SIZE = 0.2
COLORS = {"all at once": "#f47230", "slow feed": "#257de0"}


def length_rate(s):
    """Growth rate of the length, more sensitive to the supersaturation."""
    return 0.2 * s * (1 + 5 * s)


def width_rate(s):
    """Growth rate of the width."""
    return 0.2 * s


grid = pbelib.Grid2(pbelib.Grid1.linear(0, 2, 130), pbelib.Grid1.linear(0, 1, 70))
# The environment is the supersaturation y[0], and the feed rate of the solute y[1]
growth = pbelib.Growth2(
    lambda length, width, t, y: length_rate(y[0]),
    lambda length, width, t, y: width_rate(y[0]),
)
pbe = pbelib.Pbe2(grid, growth=growth)


def balance(t, u, y):
    """Feed of the solute, and consumption by the growth of both sizes."""
    s, feed = y
    consumption = length_rate(s) * grid.moment(u, (0, 2))
    consumption += 2 * width_rate(s) * grid.moment(u, (1, 1))
    return [feed - SHAPE * consumption, 0]


# Cubes with 2% of the mass of the product
seeds = grid.cell_averages(
    lambda length, width: np.exp(
        -(((length - SEED_SIZE) / 0.05) ** 2) - ((width - SEED_SIZE) / 0.05) ** 2
    )
)
seeds *= 0.02 / (SHAPE * grid.moment(seeds, (1, 2)))

# The same amount of solute, present from the start or added slowly
TIME = 50
solutions = {
    name: pbe.solve((0, TIME), seeds, y0=y0, dydt=balance, method="tsit45")
    for name, y0 in {"all at once": [1, 0], "slow feed": [0, 1 / TIME]}.items()
}

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
for name, solution in solutions.items():
    left.plot(solution.t, solution.y[:, 0], color=COLORS[name], label=name)
left.set(xlabel="Time", ylabel="Supersaturation", xlim=(0, TIME))
left.set(ylim=(0, 1), title="Supersaturation")
left.legend()

levels = [0.1, 0.5, 0.9]
distributions = {"seeds": seeds} | {n: s.u[-1] for n, s in solutions.items()}
for name, u in distributions.items():
    color = COLORS.get(name, "#666666")
    lengths, widths = grid.pivots
    right.contour(lengths, widths, u.T / u.max(), levels, colors=color)
    right.plot([], [], color=color, label=name)
right.plot([0, 1], [0, 1], ":", color="#666666", linewidth=1)
right.set(xlabel="Length $L$", ylabel="Width $W$", xlim=(0, 2), ylim=(0, 1))
right.set(aspect="equal", title="Crystals")
right.legend(loc="lower right")
plt.show()
