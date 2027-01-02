"""Measure the speed and the errors of pbelib.

Usage: `uv run benchmarks/run.py [1|2]`

It takes about a minute. With the argument `1` or `2`, only the part for one or two
internal coordinates is run. The results are written to CSV files next to this file, which
are shown in the documentation.
"""

import csv
import itertools
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pbelib import (
    Aggregation,
    Aggregation2,
    Breakage,
    Breakage2,
    Daughters,
    Daughters2,
    Flow,
    Grid1,
    Grid2,
    Growth,
    Growth2,
    Invariant,
    Pbe1,
    Pbe2,
    kernels,
)
from scipy.integrate import solve_ivp
from scipy.special import ive

HERE = Path(__file__).resolve().parent


def write(name: str, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    """Write a table, and print it."""
    with (HERE / name).open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerows([header, *rows])
    print((HERE / name).read_text())


def best_time(function: Callable[[int], Any]) -> float:
    """Shortest time of a call in seconds, of several repetitions of at least 50 ms.

    The argument is different for each call. Long calls are only repeated until they need
    1 second.
    """
    count, times, numbers = 1, [], itertools.count()
    while len(times) < 5 and count * sum(times) < 1:
        start = time.perf_counter()
        for _ in range(count):
            function(next(numbers))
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


def square(axis: Grid1) -> Grid2:
    """Grid with the same cells for both coordinates."""
    return Grid2(axis, axis)


def exponential2(grid: Grid2) -> np.ndarray:
    """Cell averages of an exponential distribution in both coordinates."""
    return grid.cell_averages(lambda x1, x2: np.exp(-x1 - x2))


CONSTANT = Aggregation2(kernels.total(kernels.constant(1)))
SAME_COMPOSITION = Breakage2(
    Invariant(lambda x1, x2: x1 + x2), Daughters2.same_composition(Daughters.uniform())
)


def calls2() -> None:
    """Time of a call for two coordinates, for a new time in each call."""
    uniform = Daughters2.same_composition(Daughters.uniform())
    cases: dict[str, dict[str, Any]] = {
        "Aggregation, built-in": {
            "aggregation": Aggregation2(kernels.total(kernels.sum(1)))
        },
        "Aggregation, function": {
            "aggregation": Aggregation2(
                lambda x1, x2, xp1, xp2, t, y: x1 + x2 + xp1 + xp2
            )
        },
        "Breakage, `Invariant`": {"breakage": SAME_COMPOSITION},
        "Breakage, function": {
            "breakage": Breakage2(lambda x1, x2, t, y: x1 + x2, uniform)
        },
        "Growth, function": {
            "growth": Growth2(lambda x1, x2, t, y: x1, lambda x1, x2, t, y: x2)
        },
    }
    sizes = (20, 40, 80)
    for method in ("rhs", "approximate_jacobian"):
        rows = []
        for name, terms in cases.items():
            row = [name]
            for n in sizes:
                grid = square(Grid1.logarithmic(1e-3, 50, n))
                u = exponential2(grid)
                function = getattr(Pbe2(grid, **terms), method)
                row.append(f"{1e3 * best_time(lambda i: function(i, u)):.3g}")  # noqa: B023
            rows.append(row)
        write(f"{method}_2d.csv", ["Term", *(f"{n}x{n} cells" for n in sizes)], rows)


def threads2() -> None:
    """Time of aggregation for several threads."""
    rows = []
    for n in (20, 40, 80):
        grid = square(Grid1.logarithmic(1e-3, 50, n))
        u = exponential2(grid)
        row = [f"{n}x{n}"]
        for threads in (1, 2, 4, 6):
            pbe = Pbe2(grid, aggregation=CONSTANT, threads=threads)
            row.append(f"{1e3 * best_time(lambda i: pbe.rhs(i, u)):.3g}")  # noqa: B023
        rows.append(row)
    header = ["Cells", "1 thread", "2 threads", "4 threads", "6 threads"]
    write("threads_2d.csv", header, rows)


def solvers2() -> None:
    """Time and error of `solve` and of the solvers of SciPy, for two coordinates."""
    log = square(Grid1.logarithmic(1e-3, 100, 40))
    linear = square(Grid1.linear(0, 10, 40))
    growth = Growth2(1.0, 0.5, nucleation=1.0)
    problems = {
        "Aggregation": (Pbe2(log, aggregation=CONSTANT), 10),
        "Breakage": (Pbe2(log, breakage=SAME_COMPOSITION), 10),
        "Growth and nucleation": (Pbe2(linear, growth=growth), 5),
    }
    rows = []
    for name, (pbe, end) in problems.items():
        grid, u0 = pbe.grid, exponential2(pbe.grid)
        accurate: dict[str, Any] = {"rtol": 1e-9, "atol_u": 1e-12}
        reference = pbe.solve((0, end), u0, method="tsit45", **accurate).u[-1]

        def own(method, pbe=pbe, end=end, u0=u0):
            options = {"method": method, "rtol": RTOL, "atol_u": ATOL}
            return pbe.solve((0, end), u0, t_eval=[end], **options).u[0]

        def scipy(method, pbe=pbe, end=end, u0=u0):
            jac = {} if method == "RK45" else {"jac": pbe.approximate_jacobian}
            result = solve_ivp(
                pbe.rhs, (0, end), u0.ravel(), method=method, rtol=RTOL, atol=ATOL, **jac
            )
            return result.y[:, -1].reshape(u0.shape)

        for label, function, method in (
            ("pbelib, bdf", own, "bdf"),
            ("pbelib, tsit45", own, "tsit45"),
            ("SciPy, BDF", scipy, "BDF"),
            ("SciPy, RK45", scipy, "RK45"),
        ):
            difference = np.abs(function(method) - reference)
            error = grid.moment(difference, (1, 0)) / grid.moment(reference, (1, 0))
            duration = best_time(lambda _: function(method))  # noqa: B023
            rows.append([name, label, f"{duration:.2g}", f"{error:.0e}"])
    write("solvers_2d.csv", ["Problem", "Solver", "Time (s)", "Error"], rows)


def convergence2() -> None:
    """Error of the number density for two coordinates, with analytical solutions."""

    def aggregation(x1, x2, t):
        # Eq. B10 of Vale and McKenna (2005), with a scaled Bessel function
        root = 2 * np.sqrt(t / (t + 2) * x1 * x2)
        return 4 / (t + 2) ** 2 * np.exp(root - x1 - x2) * ive(0, root)

    def breakage(x1, x2, t):
        v = x1 + x2
        factor = v + 2 * t * (v + 1) + t**2 * (v + 2)
        return np.exp(-v * (1 + t)) * factor / v

    def growth(x1, x2, t):
        return np.exp(-((x1 - 3 - t) ** 2) - (x2 - 3 - t / 2) ** 2)

    sizes = (20, 40, 60)
    rows = []
    cases: dict[str, tuple[Callable, dict[str, Any], Callable, float]] = {
        "Aggregation": (
            lambda n: Grid1.logarithmic(1e-2, 100, n),
            {"aggregation": CONSTANT},
            aggregation,
            5,
        ),
        "Breakage": (
            lambda n: Grid1.logarithmic(1e-2, 20, n),
            {"breakage": SAME_COMPOSITION},
            breakage,
            5,
        ),
        "Growth": (
            lambda n: Grid1.linear(0, 10, n),
            {"growth": Growth2(1.0, 0.5)},
            growth,
            3,
        ),
    }
    for name, (axis, terms, exact, end) in cases.items():
        row = [name]
        for n in sizes:
            grid = square(axis(n))
            u0 = grid.cell_averages(lambda x1, x2: exact(x1, x2, 0))  # noqa: B023
            pbe = Pbe2(grid, **terms)
            method = "bdf" if name == "Breakage" else "tsit45"
            u = pbe.solve((0, end), u0, t_eval=[end], method=method).u[0]
            expected = grid.cell_averages(lambda x1, x2: exact(x1, x2, end))  # noqa: B023
            difference = grid.moment(np.abs(u - expected), (1, 0))
            row.append(f"{difference / grid.moment(expected, (1, 0)):.1e}")
        rows.append(row)
    write("convergence_2d.csv", ["Problem", *(f"{n}x{n} cells" for n in sizes)], rows)


if __name__ == "__main__":
    parts = sys.argv[1:] or ["1", "2"]
    if "1" in parts:
        calls()
        solvers()
        convergence()
    if "2" in parts:
        calls2()
        threads2()
        solvers2()
        convergence2()
