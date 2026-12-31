"""Measure the speed and the errors of pbelib.

Usage: `uv run benchmarks/run.py`

It takes less than a minute. The results are written to CSV files next to this file, which
are shown in the documentation.
"""

import csv
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pbelib import (
    Aggregation,
    Breakage,
    Daughters,
    Flow,
    Grid1,
    Growth,
    Invariant,
    Pbe1,
    kernels,
)
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent


def write(name: str, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    """Write a table, and print it."""
    with (HERE / name).open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerows([header, *rows])
    print((HERE / name).read_text())


def best_time(function: Callable[[int], Any]) -> float:
    """Shortest time of a call in seconds, of several repetitions of at least 50 ms."""
    count, times = 1, []
    while len(times) < 5:
        start = time.perf_counter()
        for i in range(count):
            function(i)
        elapsed = time.perf_counter() - start
        if elapsed < 0.05:
            count *= 2
        else:
            times.append(elapsed / count)
    return min(times)


def exponential(grid: Grid1) -> np.ndarray:
    """Cell averages of an exponential distribution."""
    return grid.cell_averages(lambda x: np.exp(-x))


def calls() -> None:
    """Time of a call of `rhs` and `jacobian`, for a new time in each call."""
    uniform = Daughters.uniform()
    cases: dict[str, dict[str, Any]] = {
        "Aggregation, built-in": {"aggregation": Aggregation(kernels.sum(1))},
        "Aggregation, function": {"aggregation": Aggregation(lambda a, b, t, y: a + b)},
        "Breakage, `Invariant`": {"breakage": Breakage(Invariant(lambda x: x), uniform)},
        "Breakage, function": {"breakage": Breakage(lambda x, t, y: x, uniform)},
        "Growth, function": {"growth": Growth(lambda x, t, y: x)},
    }
    sizes = (50, 100, 200, 400)
    for method in ("rhs", "jacobian"):
        rows = []
        for name, terms in cases.items():
            row = [name]
            for n in sizes:
                grid = Grid1.logarithmic(1e-3, 1e3, n)
                u, function = exponential(grid), getattr(Pbe1(grid, **terms), method)
                row.append(f"{1e6 * best_time(lambda i: function(i, u)):.3g}")  # noqa: B023
            rows.append(row)
        write(f"{method}.csv", ["Term", *(f"{n} cells" for n in sizes)], rows)


# Tolerances for the comparison of the solvers, the absolute one instead of the default
RTOL, ATOL = 1e-6, 1e-9


def solvers() -> None:
    """Time and error of `solve` and of the solvers of SciPy, for the same tolerances."""
    log, linear = Grid1.logarithmic(1e-3, 1e3, 100), Grid1.linear(0, 20, 100)
    breakage = Breakage(Invariant(lambda x: x), Daughters.uniform())
    growth = Growth(Invariant(lambda x: 1 + 0 * x), nucleation=1.0)
    problems = {
        "Aggregation": (Pbe1(log, aggregation=Aggregation(kernels.constant(1))), 100),
        "Breakage": (Pbe1(log, breakage=breakage), 10),
        "Crystallizer": (Pbe1(linear, growth=growth, flow=Flow(1.0, 1.0, 1.0)), 10),
    }
    rows = []
    for name, (pbe, end) in problems.items():
        u0 = exponential(pbe.grid)
        reference = pbe.solve((0, end), u0, t_eval=[end], rtol=1e-11).u[0]

        def own(method, pbe=pbe, end=end, u0=u0):
            options = {"method": method, "rtol": RTOL, "atol_u": ATOL}
            return pbe.solve((0, end), u0, t_eval=[end], **options).u[0]

        def scipy(method, pbe=pbe, end=end, u0=u0):
            jac = {} if method == "RK45" else {"jac": pbe.jacobian}
            result = solve_ivp(
                pbe.rhs, (0, end), u0, method=method, rtol=RTOL, atol=ATOL, **jac
            )
            return result.y[:, -1]

        for label, function, method in (
            ("pbelib, bdf", own, "bdf"),
            ("pbelib, tsit45", own, "tsit45"),
            ("SciPy, LSODA", scipy, "LSODA"),
            ("SciPy, BDF", scipy, "BDF"),
            ("SciPy, RK45", scipy, "RK45"),
        ):
            difference = np.abs(function(method) - reference)
            error = pbe.grid.moment(difference, 1) / pbe.grid.moment(reference, 1)
            duration = best_time(lambda _: function(method))  # noqa: B023
            rows.append([name, label, f"{1e3 * duration:.3g}", f"{error:.0e}"])
    write("solvers.csv", ["Problem", "Solver", "Time (ms)", "Error"], rows)


def convergence() -> None:
    """Error of the number density, compared with analytical solutions."""

    def aggregation(n: int) -> tuple[Grid1, Pbe1, float, Callable]:
        grid = Grid1.logarithmic(1e-4, 1e3, n)
        pbe = Pbe1(grid, aggregation=Aggregation(kernels.constant(1)))
        return grid, pbe, 10, lambda x, t: 4 / (2 + t) ** 2 * np.exp(-2 * x / (2 + t))

    def breakage(n: int) -> tuple[Grid1, Pbe1, float, Callable]:
        grid = Grid1.logarithmic(1e-4, 1e3, n)
        term = Breakage(Invariant(lambda x: x), Daughters.uniform())
        pbe = Pbe1(grid, breakage=term)
        return grid, pbe, 10, lambda x, t: (1 + t) ** 2 * np.exp(-(1 + t) * x)

    def growth(n: int) -> tuple[Grid1, Pbe1, float, Callable]:
        grid = Grid1.linear(0, 15, n)
        pbe = Pbe1(grid, growth=Growth(1.0))
        return grid, pbe, 5, lambda x, t: np.exp(-((x - 4 - t) ** 2))

    sizes = (50, 100, 200, 400)
    rows = []
    for name, case in (
        ("Aggregation", aggregation),
        ("Breakage", breakage),
        ("Growth", growth),
    ):
        row = [name]
        for n in sizes:
            grid, pbe, end, exact = case(n)
            u0 = grid.cell_averages(lambda x: exact(x, 0))  # noqa: B023
            u = pbe.solve((0, end), u0, t_eval=[end], rtol=1e-9).u[0]
            expected = grid.cell_averages(lambda x: exact(x, end))  # noqa: B023
            error = grid.moment(np.abs(u - expected), 1) / grid.moment(expected, 1)
            row.append(f"{error:.1e}")
        rows.append(row)
    write("convergence.csv", ["Problem", *(f"{n} cells" for n in sizes)], rows)


if __name__ == "__main__":
    calls()
    solvers()
    convergence()
