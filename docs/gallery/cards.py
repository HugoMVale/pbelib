"""Drawings of the processes, for the cards of the gallery."""

from collections.abc import Iterable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle, Wedge

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
LIQUID, GRAY = "#cce3fd", "#666666"


def canvas() -> Axes:
    """Area of 6 x 3 without axes."""
    fig, ax = plt.subplots(figsize=(4, 2), layout="constrained")
    ax.set(xlim=(0, 6), ylim=(0, 3), aspect="equal")
    ax.axis("off")
    return ax


def circles(
    ax: Axes, particles: Iterable[tuple[float, float, float]], color: str = BLUE
) -> None:
    """Draw particles, given by position and radius."""
    for x, y, radius in particles:
        ax.add_patch(Circle((x, y), radius, facecolor=color, edgecolor="white"))


def arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    """Draw an arrow."""
    style = {"arrowstyle": "-|>", "mutation_scale": 16, "linewidth": 2, "color": GRAY}
    ax.add_patch(FancyArrowPatch(start, end, **style))


def crystal(ax: Axes, x: float, y: float, size: float, color: str = BLUE) -> None:
    """Draw a hexagonal crystal."""
    angle = np.pi / 6 + np.arange(6) * np.pi / 3
    corners = np.column_stack([x + size * np.cos(angle), y + size * np.sin(angle)])
    ax.add_patch(Polygon(corners, facecolor=color, edgecolor="white"))


def tank(ax: Axes, left: float, width: float) -> None:
    """Draw a tank with liquid."""
    ax.add_patch(Rectangle((left, 0.3), width, 2.0, facecolor=LIQUID))
    x = [left, left, left + width, left + width]
    ax.plot(x, [2.7, 0.3, 0.3, 2.7], color=GRAY, linewidth=2)


def aggregation() -> None:
    """Two particles form one with the same volume."""
    ax = canvas()
    circles(ax, [(0.9, 2.1, 0.6), (1.5, 0.8, 0.6)])
    arrow(ax, (2.4, 1.5), (3.6, 1.5))
    # Equal areas: the drawing has two dimensions
    circles(ax, [(4.7, 1.5, 0.6 * 2**0.5)])


def breakage() -> None:
    """One particle forms several with the same volume."""
    ax = canvas()
    circles(ax, [(1.2, 1.5, 0.95)])
    arrow(ax, (2.4, 1.5), (3.6, 1.5))
    circles(ax, [(4.4, 1.9, 0.67), (5.3, 1.0, 0.5), (4.3, 0.75, 0.35), (5.4, 2.2, 0.27)])


def equilibrium() -> None:
    """Show aggregation and breakage in both directions."""
    ax = canvas()
    circles(ax, [(0.9, 2.1, 0.6), (1.5, 0.8, 0.6)])
    arrow(ax, (2.4, 1.8), (3.6, 1.8))
    arrow(ax, (3.6, 1.2), (2.4, 1.2))
    circles(ax, [(4.7, 1.5, 0.6 * 2**0.5)])


def growth() -> None:
    """Show a particle that becomes larger."""
    ax = canvas()
    sizes = [0.25, 0.45, 0.7, 1.0]
    for x, size in zip([0.5, 1.5, 2.9, 4.9], sizes, strict=True):
        crystal(ax, x, 1.5, size)
    arrow(ax, (0.4, 0.25), (5.7, 0.25))


def seeded_batch() -> None:
    """Large crystals from seeds, and small new ones."""
    ax = canvas()
    tank(ax, 1.3, 3.4)
    for x, y in [(1.95, 0.9), (3.0, 1.6), (4.1, 1.0)]:
        crystal(ax, x, y, 0.42)
    for x, y in [(2.5, 0.6), (1.8, 1.8), (2.4, 1.3), (3.5, 0.6), (4.0, 1.9), (3.2, 0.9)]:
        crystal(ax, x, y, 0.13, ORANGE)


def crystallizer() -> None:
    """Tank with inflow and outflow."""
    ax = canvas()
    tank(ax, 1.5, 3.0)
    arrow(ax, (0.1, 2.5), (1.9, 2.5))
    arrow(ax, (4.1, 0.6), (5.9, 0.6))
    sizes = [(2.0, 0.8, 0.3), (2.8, 1.7, 0.4), (3.7, 1.5, 0.22), (3.0, 0.8, 0.15)]
    for x, y, size in [*sizes, (2.1, 1.7, 0.12), (3.7, 0.8, 0.2)]:
        crystal(ax, x, y, size)


def two_components() -> None:
    """Two pure particles form one with both components."""
    ax = canvas()
    circles(ax, [(0.9, 2.1, 0.6)])
    circles(ax, [(1.5, 0.8, 0.6)], ORANGE)
    arrow(ax, (2.4, 1.5), (3.6, 1.5))
    for start, color in ((90, BLUE), (270, ORANGE)):
        half = Wedge((4.7, 1.5), 0.6 * 2**0.5, start, start + 180)
        half.set(facecolor=color, edgecolor="white")
        ax.add_patch(half)


def crystal_shape() -> None:
    """Show a seed that becomes a needle or a compact crystal."""
    ax = canvas()
    for x, y, length, width in [
        (0.5, 1.25, 0.5, 0.5),
        (3.3, 2.1, 2.5, 0.5),
        (3.9, 0.3, 1.12, 1.12),
    ]:
        ax.add_patch(Rectangle((x, y), length, width, facecolor=BLUE))
    arrow(ax, (1.3, 1.7), (3.0, 2.3))
    arrow(ax, (1.3, 1.3), (3.5, 0.9))
