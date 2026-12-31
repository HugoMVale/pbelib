"""Continuous crystallizer: start-up, and direct calculation of the steady state."""

import matplotlib.pyplot as plt
import numpy as np
import pbelib
from scipy.optimize import root

# All quantities are dimensionless. The only environment variable is the supersaturation
TAU = 1.0  # Residence time
FEED = 1.0  # Supersaturation of the feed
SHAPE = 20.0  # Solute in a crystal of size L is SHAPE * L**3


def growth_rate(s):
    """Growth rate of the crystals."""
    return s


def nucleation_rate(s):
    """Nucleation rate, more sensitive to the supersaturation than growth."""
    return s**3


grid = pbelib.Grid1.linear(0, 12, 200)
pbe = pbelib.Pbe1(
    grid,
    growth=pbelib.Growth(
        lambda size, t, y: growth_rate(y[0]),
        nucleation=lambda t, y: nucleation_rate(y[0]),
    ),
    flow=pbelib.Flow(volume=TAU, inflow=1.0, outflow=1.0),
)


def balance(t, u, y):
    """Balance of the solute: flow, and consumption by the growth of the crystals."""
    consumption = 3 * SHAPE * growth_rate(y[0]) * grid.moment(u, 2)
    return (FEED - y) / TAU - consumption


# Standalone mode: start-up without crystals
solution = pbe.solve((0, 30), np.zeros(grid.ncells), y0=[FEED], dydt=balance)


# Embedded mode: find the state that does not change, with SciPy
def rates(state):
    """Rate of change of all variables."""
    u, y = state[:-1], state[-1:]
    return np.concatenate([pbe.rhs(0, u, y), balance(0, u, y)])


guess = np.append(np.exp(-grid.centers), 0.5)
steady = root(rates, guess, tol=1e-10)
assert steady.success

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
left.plot(solution.t, solution.y[:, 0], color="#257de0")
left.axhline(steady.x[-1], color="#666666", linestyle="--")
left.text(30, steady.x[-1] + 0.02, "steady state", ha="right")
left.set(xlabel="Time", ylabel="Supersaturation", ylim=(0, None), title="Start-up")

right.plot(grid.centers, steady.x[:-1], color="#257de0", label="steady state (root)")
right.plot(
    grid.centers,
    solution.u[-1],
    "o",
    color="#f47230",
    markevery=8,
    label="t = 30 (solve)",
)
right.set(xlabel="Size $L$", ylabel="Number density $u$", title="Crystals")
right.set(xlim=(0, 6), ylim=(1e-6, None), yscale="log")
right.legend()
plt.show()
